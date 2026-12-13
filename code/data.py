"""Loading of the pre-processed arrays and tf.data pipelines."""
import os

import numpy as np
import tensorflow as tf

from common import NUM_CLASSES, PREP_DIR


def _resize_uint8(X, size, batch=2048):
    """Anti-aliased resize of a uint8 image array [N,S,S,3] -> [N,size,size,3]."""
    out = np.empty((len(X), size, size, 3), dtype=np.uint8)
    for i in range(0, len(X), batch):
        r = tf.image.resize(np.asarray(X[i:i + batch], dtype=np.float32), (size, size),
                            method="bilinear", antialias=True)
        out[i:i + batch] = np.clip(np.round(r.numpy()), 0, 255).astype(np.uint8)
    return out


def load_images(split, key, size, prep_dir=PREP_DIR):
    """Load an image array (e.g. key='cls_X_sq') at the requested resolution (cached)."""
    d = os.path.join(prep_dir, split)
    base = np.load(os.path.join(d, f"{key}.npy"), mmap_mode="r")
    if base.shape[1] == size:
        return np.asarray(base)
    cache = os.path.join(d, f"{key}_{size}.npy")
    if not os.path.exists(cache):
        np.save(cache, _resize_uint8(base, size))
    return np.load(cache)


def load_cls(split, crop="sq", size=48, with_bg=False, prep_dir=PREP_DIR):
    d = os.path.join(prep_dir, split)
    X = load_images(split, f"cls_X_{crop}", size, prep_dir)
    y = np.load(os.path.join(d, "cls_y.npy")).astype(np.int32)
    geom = np.load(os.path.join(d, "cls_geom.npy")).astype(np.float32)
    if with_bg:
        Xb = load_images(split, "bg_X", size, prep_dir)
        X = np.concatenate([X, Xb])
        y = np.concatenate([y, np.full(len(Xb), NUM_CLASSES, dtype=np.int32)])
        geom = np.concatenate([geom, np.zeros((len(Xb), geom.shape[1]), np.float32)])
    return X, y, geom


def load_reg(split, size=64, prep_dir=PREP_DIR):
    d = os.path.join(prep_dir, split)
    X = load_images(split, "reg_X", size, prep_dir)
    y = np.load(os.path.join(d, "reg_y.npy")).astype(np.int32)
    t = np.load(os.path.join(d, "reg_t.npy")).astype(np.float32)          # x, y, w, h (normalised)
    win = np.load(os.path.join(d, "reg_win.npy")).astype(np.float32)      # x0, y0, L (640-px image)
    scale = np.load(os.path.join(d, "reg_scale.npy")).astype(np.float32)  # 640-px / original
    return X, y, t, win, scale


def xywh_to_cxcywh(t):
    return np.stack([t[:, 0] + t[:, 2] / 2, t[:, 1] + t[:, 3] / 2, t[:, 2], t[:, 3]], 1).astype(np.float32)


def cxcywh_to_xywh(b):
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]], 1).astype(np.float32)


def stratified_subset(y, n, seed=0):
    """Random stratified subset of size ~n (keeps class proportions)."""
    if n is None or n >= len(y):
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        ic = np.flatnonzero(y == c)
        k = max(1, int(round(n * len(ic) / len(y))))
        idx.append(rng.choice(ic, size=min(k, len(ic)), replace=False))
    return np.sort(np.concatenate(idx))


def make_ds(inputs, targets, batch, shuffle, seed=0):
    ds = tf.data.Dataset.from_tensor_slices((inputs, targets))
    if shuffle:
        ds = ds.shuffle(min(len(targets), 20000), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def reg_flip_aug(img, cls, box):
    """Horizontal flip augmentation for the regression problem: the target box
    (cx, cy, w, h) must be flipped consistently with the image."""
    flip = tf.random.uniform(()) < 0.5
    img = tf.cond(flip, lambda: tf.image.flip_left_right(img), lambda: img)
    box = tf.cond(flip, lambda: tf.stack([1.0 - box[0], box[1], box[2], box[3]]), lambda: box)
    img = tf.image.random_brightness(tf.cast(img, tf.float32), 20.0)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, cls, box
