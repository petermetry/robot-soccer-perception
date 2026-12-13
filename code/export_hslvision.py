#!/usr/bin/env python3
"""
Export a compact copy of the HSLVision dataset (whirlwind-ams/hslvision, CC BY 4.0).

Run this ONCE, either locally or in Google Colab:

    pip install datasets pyarrow pillow
    python export_hslvision.py --out hslvision_export

It streams every split (train / valid / test), downsizes each image so that its
longer side is at most 640 px (JPEG, quality 90), and writes:

    hslvision_export/
        hslvision640_<split>_<k>.zip      # images, max 800 per zip (~50-70 MB each)
        hslvision640_<split>.json         # annotations in ORIGINAL pixel coordinates
                                          # + the scale factor applied to the image
        weights/                          # ImageNet weights for transfer learning (optional)

Total size is roughly 350-450 MB. Annotations are kept in original coordinates so
that the exact HSLVision format can be reproduced at prediction time.
"""
import argparse
import io
import json
import os
import time
import urllib.request
import zipfile

MAX_SIDE = 640
PER_ZIP = 800

WEIGHT_URLS = {
    "vgg16_notop.h5": "https://storage.googleapis.com/tensorflow/keras-applications/vgg16/"
                      "vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5",
    "mobilenet_v2_1.0_96_notop.h5": "https://storage.googleapis.com/tensorflow/keras-applications/"
                                    "mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5",
    "mobilenet_v2_1.0_128_notop.h5": "https://storage.googleapis.com/tensorflow/keras-applications/"
                                     "mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_128_no_top.h5",
}


def export_split(split, out_dir):
    from datasets import load_dataset
    from PIL import Image

    ds = load_dataset("whirlwind-ams/hslvision", split=split, streaming=True)
    records, zf, shard, n_in_shard = [], None, 0, 0
    t0 = time.time()
    for i, s in enumerate(ds):
        if zf is None or n_in_shard >= PER_ZIP:
            if zf is not None:
                zf.close()
            zf = zipfile.ZipFile(os.path.join(out_dir, f"hslvision640_{split}_{shard:02d}.zip"),
                                 "w", compression=zipfile.ZIP_STORED)
            shard, n_in_shard = shard + 1, 0
        img = s["image"].convert("RGB")
        W, H = img.size
        scale = min(1.0, MAX_SIDE / max(W, H))
        if scale < 1.0:
            img = img.resize((round(W * scale), round(H * scale)), Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        name = f"{split}/{int(s['image_id']):06d}.jpg"
        zf.writestr(name, buf.getvalue())
        n_in_shard += 1
        obj = s["objects"]
        records.append({
            "image_id": int(s["image_id"]),
            "filename": s["filename"],
            "width": int(s["width"]), "height": int(s["height"]),
            "img_w": W, "img_h": H,               # actual decoded size (should equal width/height)
            "scale": scale, "file": name,
            "objects": {
                "id": [int(v) for v in obj["id"]],
                "area": [float(v) for v in obj["area"]],
                "bbox": [[float(c) for c in b] for b in obj["bbox"]],
                "category": [int(v) for v in obj["category"]],
            },
        })
        if (i + 1) % 100 == 0:
            print(f"  {split}: {i + 1} images ({time.time() - t0:.0f}s)", flush=True)
    if zf is not None:
        zf.close()
    with open(os.path.join(out_dir, f"hslvision640_{split}.json"), "w") as f:
        json.dump(records, f)
    print(f"{split}: {len(records)} images exported in {time.time() - t0:.0f}s")


def download_weights(out_dir):
    wdir = os.path.join(out_dir, "weights")
    os.makedirs(wdir, exist_ok=True)
    for fname, url in WEIGHT_URLS.items():
        dst = os.path.join(wdir, fname)
        if os.path.exists(dst):
            continue
        try:
            print("downloading", fname)
            urllib.request.urlretrieve(url, dst)
        except Exception as e:  # weights are optional
            print("  could not download", fname, "->", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hslvision_export")
    ap.add_argument("--splits", default="train,valid,test")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    download_weights(args.out)
    for sp in args.splits.split(","):
        export_split(sp, args.out)
    print("Done. Folder:", os.path.abspath(args.out))
