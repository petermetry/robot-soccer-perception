#!/usr/bin/env python3
"""
Label Studio I/O for the Booster T2 images (server URL in the LS_URL environment variable).
Standard library only, so it runs on any Python >= 3.8.

  download : fetch a batch of 50 tasks (images + existing annotations):
             batch b = tasks (b-1)*50+1 ... b*50
      python t2_labelstudio.py download --batch 22 --out t2_batch

  makepreds: auto-labels of predict_t2.py -> one file <task_id>_pred.json per task
             (one Label Studio result per line)
      python t2_labelstudio.py makepreds --tasks t2_batch/tasks.json --labels out/t2/t2_labels.json --out t2_preds

  upload   : upload the <task_id>_pred.json files as annotations of the tasks (dry run
             unless --commit is given)
      python t2_labelstudio.py upload --preds t2_preds --commit

  convert  : Label Studio annotations of the downloaded tasks -> HSLVision format
             (ground truth for the quantitative comparison)
      python t2_labelstudio.py convert --tasks t2_batch/tasks.json --out t2_batch/gt_hsl.json

The token is the "Personal Access Token" of Account & Settings. Pass it with --token, or set the
environment variable LS_TOKEN, or type it when asked; it is never written to disk.
"""
import argparse
import getpass
import glob
import json
import os
import re
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request

LS_URL = os.environ.get("LS_URL", "http://localhost:8080")
HOST = "{0.scheme}://{0.netloc}".format(urllib.parse.urlparse(LS_URL))
# HSLVision category id -> Label Studio label (robot label is resolved from the project config)
HSL2LS = {1: "Ball", 2: "Goalpost", 3: None, 4: "L-Intersections", 5: "Penalty Marks",
          6: "T-Intersections", 7: "X-Intersections"}


def get_token(a):
    return a.token or os.environ.get("LS_TOKEN") or getpass.getpass("Label Studio access token: ").strip()


class Client:
    def __init__(self, token, base=LS_URL):
        self.base = base.rstrip("/")
        self.auth = self._authorise(token)

    def _authorise(self, token):
        # Personal Access Tokens are JWT refresh tokens -> exchange for a short-lived access token
        try:
            req = urllib.request.Request(self.base + "/api/token/refresh/", method="POST",
                                         data=json.dumps({"refresh": token}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return "Bearer " + json.load(r)["access"]
        except Exception:
            return "Token " + token          # legacy API token

    def request(self, path, method="GET", data=None, raw=False):
        prefix = urllib.parse.urlparse(self.base).path            # e.g. /labelstudio
        url = path if path.startswith("http") else (HOST + path if prefix and path.startswith(prefix + "/")
                                                    else self.base + path)
        req = urllib.request.Request(url, method=method, headers={"Authorization": self.auth,
                                                                  "Content-Type": "application/json"},
                                     data=None if data is None else json.dumps(data).encode())
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
        return body if raw else json.loads(body.decode() or "null")

    def tasks(self, project, page_size=500):
        page = 1
        while True:
            try:
                res = self.request(f"/api/tasks?project={project}&page={page}&page_size={page_size}&fields=all")
            except urllib.error.HTTPError as e:
                if e.code == 404:          # past the last page
                    return
                raise
            items = res["tasks"] if isinstance(res, dict) else res
            if not items:
                return
            for t in items:
                yield t
            page += 1


def image_size(data):
    """(width, height) of a PNG/JPEG from its bytes, without extra dependencies."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    i = 2
    while i < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    return None, None


def cmd_download(a):
    cl = Client(get_token(a))
    me = cl.request("/api/current-user/whoami")
    print("connected as", me.get("email"))
    batch = a.batch
    ids = list(range((batch - 1) * 50 + 1, batch * 50 + 1)) + list(a.extra_ids or [])
    print(f"batch-{batch:03d}, tasks {ids[0]}..{(batch) * 50}")
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    sel = []
    for tid in ids:
        try:
            t = cl.request(f"/api/tasks/{tid}")
        except urllib.error.HTTPError as e:
            print(f"task {tid}: HTTP {e.code}, skipped")
            continue
        url = t["data"]["image"]
        name = f"{tid}_" + os.path.basename(urllib.parse.unquote(url.split("d=")[-1]))
        dst = os.path.join(a.out, "images", name)
        if not os.path.exists(dst):
            with open(dst, "wb") as f:
                f.write(cl.request(url, raw=True))
        with open(dst, "rb") as f:
            t["_local_file"], t["_size"] = name, image_size(f.read())
        t["_in_batch"] = tid not in (a.extra_ids or [])
        sel.append(t)
        print(f"task {tid}: {name} {t['_size']} annotations={len(t.get('annotations', []))}")
    with open(os.path.join(a.out, "tasks.json"), "w") as f:
        json.dump(sel, f, indent=1)
    try:
        labels = ls_labels(cl, a.project)
        with open(os.path.join(a.out, "labels.json"), "w") as f:
            json.dump(labels, f)
        print("project labels:", labels)
    except Exception as e:
        print("could not read the label configuration:", e)
    print(f"{len(sel)} tasks saved to", os.path.abspath(a.out))


def ls_labels(cl, project):
    cfg = cl.request(f"/api/projects/{project}")["label_config"]
    return re.findall(r'<Label[^>]*value="([^"]+)"', cfg)


def ls_result(cat_name, W, H, b, rid=None, origin="prediction"):
    """Label Studio result items for one box (Label Studio annotation format).
    Robot boxes also get the per-region 'robot_model' choice required by the project ("Unknown")."""
    v = {"x": 100 * b[0] / W, "y": 100 * b[1] / H, "width": 100 * b[2] / W, "height": 100 * b[3] / H, "rotation": 0}
    box = {"id": rid, "from_name": "bbox", "to_name": "image", "image_rotation": 0, "origin": origin,
           "type": "rectanglelabels", "original_width": W, "original_height": H,
           "value": {**v, "rectanglelabels": [cat_name]}}
    out = [box]
    if cat_name.lower().startswith("robot"):
        out.append({"id": rid, "from_name": "robot_model", "to_name": "image", "type": "choices", "origin": origin,
                    "value": {**v, "choices": ["Unknown"]}})
    return out


PATTERNS = {1: r"ball", 2: r"goal", 3: r"robot|k1|t2|booster|player", 4: r"^l\b|^l[- ]", 5: r"penalty",
            6: r"^t\b|^t[- ]", 7: r"^x\b|^x[- ]"}


def resolve_names(labels):
    """HSLVision category id -> label name used in the Label Studio project."""
    names = dict(HSL2LS)
    for cat, pat in PATTERNS.items():
        hit = [l for l in labels if re.search(pat, l.strip(), re.I)]
        if hit:
            names[cat] = hit[0]
    return names


def cmd_makepreds(a):
    tasks = [t for t in json.load(open(a.tasks)) if t.get("_in_batch", True)]
    labels = {os.path.basename(r["filename"]): r for r in json.load(open(a.labels))}
    lab_file = os.path.join(os.path.dirname(a.tasks), "labels.json")
    names = resolve_names(json.load(open(lab_file))) if os.path.exists(lab_file) else dict(HSL2LS)
    if names.get(3) is None:
        names[3] = a.robot_label
    print("label names:", names)
    os.makedirs(a.out, exist_ok=True)
    n, hsl = 0, []
    for t in tasks:
        rec = labels.get(t["_local_file"])
        if rec is None:
            continue
        W, H = t["_size"]                       # Label Studio image size (pixels)
        sx, sy = W / rec["width"], H / rec["height"]
        res = [item for k, (b, c) in enumerate(zip(rec["objects"]["bbox"], rec["objects"]["category"]))
               for item in ls_result(names[c], W, H, [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], rid=f"t{t['id']}r{k}")]
        with open(os.path.join(a.out, f"{t['id']}_pred.json"), "w") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        n += 1
        # same labels in the HSLVision format: image_id = Label Studio task id
        hsl.append({"image_id": t["id"], "filename": t["data"].get("filename", t["_local_file"]),
                    "width": W, "height": H,
                    "objects": {"id": list(range(1, len(res) + 1)),
                                "area": [round(b[2] * b[3] * sx * sy, 2) for b in rec["objects"]["bbox"]],
                                "bbox": [[round(b[0] * sx, 2), round(b[1] * sy, 2), round(b[2] * sx, 2), round(b[3] * sy, 2)]
                                         for b in rec["objects"]["bbox"]],
                                "category": rec["objects"]["category"]}})
    print(f"{n} prediction files written to {a.out}")
    if a.hsl_out:
        with open(a.hsl_out, "w") as f:
            json.dump(hsl, f, indent=1)
        print("HSLVision-format labels written to", a.hsl_out)


def cmd_upload(a):
    files = sorted(glob.glob(os.path.join(a.preds, "*_pred.json")))
    cl = Client(get_token(a)) if a.commit else None
    if cl:
        labels = ls_labels(cl, a.project)
        print("project labels:", labels)
    for fn in files:
        tid = int(os.path.basename(fn).split("_")[0])
        res = [json.loads(l) for l in open(fn) if l.strip()]
        n_box = sum(r["type"] == "rectanglelabels" for r in res)
        if cl:
            bad = {r["value"]["rectanglelabels"][0] for r in res if r["type"] == "rectanglelabels"} - set(labels)
            if bad:
                sys.exit(f"labels {bad} are not in the project configuration {labels}")
            out = cl.request(f"/api/tasks/{tid}/annotations/", method="POST",
                             data={"result": res, "was_cancelled": False, "ground_truth": False})
            print(f"task {tid}: annotation {out.get('id')} with {n_box} boxes")
        else:
            print(f"[dry run] task {tid}: {n_box} boxes")
    if not cl:
        print("dry run only: add --commit to upload")


def cmd_convert(a):
    """Label Studio annotations -> HSLVision records (latest annotation of each task)."""
    name2cat = {v: k for k, v in HSL2LS.items() if v}
    out = []
    for t in json.load(open(a.tasks)):
        anns = [x for x in t.get("annotations", []) if not x.get("was_cancelled")]
        if not anns:
            continue
        # the most complete annotation (most boxes), latest first in case of ties
        ann = sorted(anns, key=lambda x: (len(x.get("result", [])), x.get("updated_at", "")))[-1]
        W, H = t.get("_size") or (None, None)
        boxes, cats = [], []
        for r in ann["result"]:
            if r.get("type") != "rectanglelabels":
                continue
            v = r["value"]
            W = W or r.get("original_width")
            H = H or r.get("original_height")
            lab = v["rectanglelabels"][0]
            cat = name2cat.get(lab, 3 if re.search(r"robot|k1|t2|booster|player", lab, re.I) else None)
            if cat is None:
                continue
            boxes.append([v["x"] * W / 100, v["y"] * H / 100, v["width"] * W / 100, v["height"] * H / 100])
            cats.append(cat)
        out.append({"image_id": t["id"], "filename": t.get("_local_file", t["data"]["image"]), "width": W, "height": H,
                    "objects": {"id": list(range(1, len(boxes) + 1)), "area": [b[2] * b[3] for b in boxes],
                                "bbox": boxes, "category": cats}})
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{len(out)} annotated tasks written to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--token", default=None)
    d.add_argument("--batch", type=int, required=True, help="batch number b: tasks (b-1)*50+1 ... b*50")
    d.add_argument("--project", type=int, default=1)
    d.add_argument("--extra_ids", type=int, nargs="*", default=[1, 4901, 4902],
                   help="other tasks to download (default: tasks that already have reference annotations)")
    d.add_argument("--out", default="t2_batch")
    m = sub.add_parser("makepreds")
    m.add_argument("--tasks", required=True)
    m.add_argument("--labels", required=True, help="t2_labels.json written by predict_t2.py")
    m.add_argument("--out", default="t2_preds")
    m.add_argument("--robot_label", default="Robot")
    m.add_argument("--hsl_out", default=None, help="also write the batch labels in the HSLVision format")
    u = sub.add_parser("upload")
    u.add_argument("--token", default=None)
    u.add_argument("--project", type=int, default=1)
    u.add_argument("--preds", default="t2_preds")
    u.add_argument("--commit", action="store_true")
    c = sub.add_parser("convert")
    c.add_argument("--tasks", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    {"download": cmd_download, "makepreds": cmd_makepreds, "upload": cmd_upload, "convert": cmd_convert}[a.cmd](a)
