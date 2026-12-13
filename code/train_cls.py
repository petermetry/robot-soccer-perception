"""
CLASSIFICATION: (image, bounding box) -> object class (7 classes).

Groups of experiments
  search : one-factor-at-a-time hyper-parameter search around a base configuration,
           on a stratified subset of the training set, model selection on VALID split
  final  : best configuration(s) retrained on the full training set, evaluated on TEST
  hogsvm : classical baseline, HOG + colour histogram features + linear SVM
  detector : 8-class variant (7 classes + background) used by the T2 auto-labeller

Usage:  python train_cls.py --group search|final|hogsvm|detector [--only NAME]
"""
import argparse
import copy
import os
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

import models
from common import CLASS_NAMES, NUM_CLASSES, OUT_DIR, ensure_dir, load_json, save_json, set_seed
from data import load_cls, make_ds, stratified_subset

BASE = dict(model="soccernet", size=48, crop="sq", width=16, blocks=3, head="gap", dense=128,
            dropout=0.4, l2=1e-4, bn=True, aug=1, optimizer="adam", lr=1e-3, batch=128,
            class_weight=False, geom=False, epochs=10, patience=3, n_train=15000, seed=1)

# one-factor-at-a-time variations around BASE (search group)
SEARCH = {
    "base": {},
    "lenet32": dict(model="lenet", size=32, aug=0),
    "lenet32_aug": dict(model="lenet", size=32, aug=1),
    "size32": dict(size=32),
    "size64": dict(size=64),
    "crop_warp": dict(crop="wp"),
    "width32": dict(width=32),
    "head_flatten": dict(head="flatten"),
    "sgd_lr1e-2": dict(optimizer="sgd", lr=1e-2),
    "adam_lr3e-4": dict(lr=3e-4),
    "no_reg": dict(dropout=0.0, l2=0.0),
    "no_bn": dict(bn=False),
    "aug0": dict(aug=0),
    "aug2": dict(aug=2),
    "class_weight": dict(class_weight=True),
    "geom_fusion": dict(geom=True),
}


# stage 2: combinations of the changes that helped in stage 1 (same subset, larger budget)
_R = dict(head="flatten", epochs=15, patience=4)
REFINE = {
    "flat": dict(_R),
    "flat_warp": dict(_R, crop="wp"),
    "flat_warp_lightreg": dict(_R, crop="wp", dropout=0.2, l2=1e-5),
    "flat_warp_32": dict(_R, crop="wp", size=32),
    "flat_warp_aug0": dict(_R, crop="wp", aug=0),
    "flat_warp_geom": dict(_R, crop="wp", geom=True),
    "flat_warp_bnm09": dict(_R, crop="wp", bn_momentum=0.9),
}


def build(cfg, n_classes):
    shape = (cfg["size"], cfg["size"], 3)
    if cfg["model"] == "lenet":
        m = models.lenet(shape, n_classes, aug=cfg["aug"])
    elif cfg["model"] == "soccernet":
        m = models.soccernet(shape, n_classes, width=cfg["width"], blocks=cfg["blocks"], dense=cfg["dense"],
                             dropout=cfg["dropout"], l2=cfg["l2"], bn=cfg["bn"], aug=cfg["aug"],
                             head=cfg["head"], n_geom=6 if cfg["geom"] else 0,
                             bn_momentum=cfg.get("bn_momentum", 0.99))
    elif cfg["model"] == "mobilenet":
        m = models.mobilenet_transfer(shape, n_classes, dropout=cfg["dropout"], aug=cfg["aug"],
                                      trainable_from=cfg.get("trainable_from"), weights_file=cfg.get("weights_file"))
    else:
        raise ValueError(cfg["model"])
    m.compile(optimizer=models.make_optimizer(cfg["optimizer"], cfg["lr"]),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


class EpochTimer(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.time() - self.t0)


def inputs_of(cfg, X, G, gstats):
    if cfg["geom"]:
        return {"image": X, "geom": (G - gstats[0]) / gstats[1]}
    return X


def evaluate(model, cfg, X, G, y, gstats, n_classes, names):
    t0 = time.time()
    p = model.predict(inputs_of(cfg, X, G, gstats), batch_size=512, verbose=0)
    dt = time.time() - t0
    yp = p.argmax(1)
    labels = list(range(n_classes))
    return {
        "accuracy": float(accuracy_score(y, yp)),
        "macro_f1": float(f1_score(y, yp, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y, yp, average="weighted", labels=labels, zero_division=0)),
        "report": classification_report(y, yp, labels=labels, target_names=names, digits=3,
                                        output_dict=True, zero_division=0),
        "report_txt": classification_report(y, yp, labels=labels, target_names=names, digits=3, zero_division=0),
        "confusion": confusion_matrix(y, yp, labels=labels).tolist(),
        "infer_ms_per_sample": 1000 * dt / len(y),
    }, p


def run(name, cfg, group, test=False, with_bg=False):
    set_seed(cfg["seed"])
    out = ensure_dir(OUT_DIR, "cls", group, name)
    if os.environ.get("RESUME") and os.path.exists(os.path.join(out, "result.json")):
        print("already done:", name, flush=True)   # resume after an interruption
        return load_json(os.path.join(out, "result.json"))
    n_classes = NUM_CLASSES + (1 if with_bg else 0)
    names = CLASS_NAMES + (["Background"] if with_bg else [])
    Xtr, ytr, Gtr = load_cls("train", cfg["crop"], cfg["size"], with_bg)
    Xva, yva, Gva = load_cls("valid", cfg["crop"], cfg["size"], with_bg)
    idx = stratified_subset(ytr, cfg["n_train"], seed=cfg["seed"])
    Xtr, ytr, Gtr = Xtr[idx], ytr[idx], Gtr[idx]
    gstats = (Gtr.mean(0), Gtr.std(0) + 1e-6)
    model = build(cfg, n_classes)
    cw = None
    if cfg["class_weight"]:
        w = compute_class_weight("balanced", classes=np.arange(n_classes), y=ytr)
        cw = {i: float(v) for i, v in enumerate(w)}
    tr = make_ds(inputs_of(cfg, Xtr, Gtr, gstats), ytr, cfg["batch"], True, cfg["seed"])
    va = make_ds(inputs_of(cfg, Xva, Gva, gstats), yva, 512, False)
    timer = EpochTimer()
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["patience"], restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(1, cfg["patience"] - 1)),
           timer]
    print(f"\n=== [{group}] {name}: {cfg}  (train={len(ytr)}, valid={len(yva)}) params={model.count_params()}",
          flush=True)
    t0 = time.time()
    h = model.fit(tr, validation_data=va, epochs=cfg["epochs"], class_weight=cw, callbacks=cbs, verbose=2)
    train_time = time.time() - t0
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    res = {"name": name, "group": group, "cfg": cfg, "params": int(model.count_params()),
           "n_train": int(len(ytr)), "epochs_run": len(hist["loss"]),
           "best_epoch": int(np.argmin(hist["val_loss"]) + 1), "train_time_s": train_time,
           "epoch_times_s": timer.times, "history": hist}
    res["valid"], _ = evaluate(model, cfg, Xva, Gva, yva, gstats, n_classes, names)
    if test:
        Xte, yte, Gte = load_cls("test", cfg["crop"], cfg["size"], with_bg)
        res["test"], p = evaluate(model, cfg, Xte, Gte, yte, gstats, n_classes, names)
        np.save(os.path.join(out, "test_probs.npy"), p)
        print(res["test"]["report_txt"], flush=True)
    res["gstats"] = [gstats[0].tolist(), gstats[1].tolist()]
    model.save(os.path.join(out, "model.keras"))
    save_json(res, os.path.join(out, "result.json"))
    print(f"--> {name}: valid acc={res['valid']['accuracy']:.4f} macroF1={res['valid']['macro_f1']:.4f} "
          f"time={train_time:.0f}s epochs={res['epochs_run']}", flush=True)
    tf.keras.backend.clear_session()
    return res


# --------------------------------------------------------------------------
# classical baseline: HOG + colour histogram + linear SVM (sklearn)
# --------------------------------------------------------------------------
def hog_features(X):
    from skimage.color import rgb2gray, rgb2hsv
    from skimage.feature import hog
    feats = []
    for img in X:
        g = rgb2gray(img)
        f = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
        hsv = rgb2hsv(img)
        ch = np.concatenate([np.histogram(hsv[..., k], bins=16, range=(0, 1))[0] for k in range(3)]) / g.size
        feats.append(np.concatenate([f, ch]).astype(np.float32))
    return np.stack(feats)


def run_hogsvm(size=48):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    out = ensure_dir(OUT_DIR, "cls", "hogsvm")
    data = {}
    for sp in ["train", "valid", "test"]:
        X, y, _ = load_cls(sp, "sq", size)
        t0 = time.time()
        data[sp] = (hog_features(X), y)
        print(sp, "HOG features", data[sp][0].shape, f"{time.time() - t0:.0f}s", flush=True)
    results = {}
    for C in [0.001, 0.01, 0.1]:
        clf = make_pipeline(StandardScaler(), LinearSVC(C=C, max_iter=5000))
        t0 = time.time()
        clf.fit(*data["train"])
        tt = time.time() - t0
        yp = clf.predict(data["valid"][0])
        results[str(C)] = {"train_time_s": tt, "valid_acc": float(accuracy_score(data["valid"][1], yp)),
                           "valid_macro_f1": float(f1_score(data["valid"][1], yp, average="macro"))}
        print("C", C, results[str(C)], flush=True)
    bestC = max(results, key=lambda c: results[c]["valid_macro_f1"])
    clf = make_pipeline(StandardScaler(), LinearSVC(C=float(bestC), max_iter=5000))
    t0 = time.time()
    clf.fit(*data["train"])
    tt = time.time() - t0
    t1 = time.time()
    yp = clf.predict(data["test"][0])
    inf = (time.time() - t1) * 1000 / len(yp)
    yt = data["test"][1]
    res = {"search": results, "best_C": float(bestC), "train_time_s": tt, "feat_dim": int(data["train"][0].shape[1]),
           "test": {"accuracy": float(accuracy_score(yt, yp)), "macro_f1": float(f1_score(yt, yp, average="macro")),
                    "weighted_f1": float(f1_score(yt, yp, average="weighted")),
                    "report": classification_report(yt, yp, target_names=CLASS_NAMES, digits=3, output_dict=True),
                    "report_txt": classification_report(yt, yp, target_names=CLASS_NAMES, digits=3),
                    "confusion": confusion_matrix(yt, yp).tolist(), "infer_ms_per_sample": inf}}
    print(res["test"]["report_txt"])
    save_json(res, os.path.join(out, "result.json"))


def best_search_cfg(metric="macro_f1", exclude=("lenet",), group=None):
    best, best_v = None, -1
    if group is None:
        group = "refine" if os.path.isdir(os.path.join(OUT_DIR, "cls", "refine")) else "search"
    root = os.path.join(OUT_DIR, "cls", group)
    for n in sorted(os.listdir(root)):
        p = os.path.join(root, n, "result.json")
        if not os.path.exists(p):
            continue
        r = load_json(p)
        if any(n.startswith(e) for e in exclude):
            continue
        if r["valid"][metric] > best_v:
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

    if args.group in ("search", "refine"):
        for name, var in (SEARCH if args.group == "search" else REFINE).items():
            if args.only and name not in args.only.split(","):
                continue
            cfg = {**BASE, **var, **over}
            run(name, cfg, args.group)
    elif args.group == "final":
        cfg_best, best_name = best_search_cfg()
        finals = {
            "soccernet_best": {**cfg_best, "n_train": None, "epochs": 40, "patience": 6},
            # LeNet-5: the better of the two search variants (no augmentation)
            "lenet": {**BASE, **SEARCH["lenet32"], "crop": cfg_best["crop"], "n_train": None, "epochs": 40,
                      "patience": 6},
            # transfer learning from ImageNet: frozen backbone, then fine-tuning of the last blocks
            "mobilenet_frozen": {**BASE, "model": "mobilenet", "size": 64, "crop": cfg_best["crop"], "aug": 1,
                                 "dropout": 0.3, "lr": 1e-3, "n_train": None, "epochs": 20, "patience": 4},
            "mobilenet_ft": {**BASE, "model": "mobilenet", "size": 64, "crop": cfg_best["crop"], "aug": 1,
                             "dropout": 0.3, "trainable_from": "block_13", "lr": 3e-4, "n_train": None,
                             "epochs": 20, "patience": 4},
        }
        for name, cfg in finals.items():
            if args.only and name not in args.only.split(","):
                continue
            cfg = {**cfg, **over}
            cfg["selected_from"] = best_name if name == "soccernet_best" else None
            try:
                run(name, cfg, "final", test=True)
            except (OSError, FileNotFoundError, ValueError) as e:
                print("skipped", name, "->", e, flush=True)
    elif args.group == "hogsvm":
        run_hogsvm()
    elif args.group == "detector":
        cfg_best, _ = best_search_cfg()
        # sliding windows are square, so the detector classifier is trained on square context crops
        # (the square and warped crops were equivalent in the refinement stage: 96.42 vs 96.36 macro-F1)
        cfg = {**cfg_best, "crop": "sq", "n_train": None, "epochs": 30, "patience": 5, "class_weight": False,
               "geom": False, **over}
        run("detector8", cfg, "detector", test=True, with_bg=True)
    else:
        raise ValueError(args.group)
