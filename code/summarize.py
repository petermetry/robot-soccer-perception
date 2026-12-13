"""Collect all results into LaTeX tables and figures for the report."""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import viz
from common import CLASS_NAMES, OUT_DIR, PREP_DIR, ensure_dir, load_json

ASSETS = os.environ.get("HSL_ASSETS", os.path.join(os.path.dirname(OUT_DIR), "report", "assets"))

CLS_FACTOR = {"base": "-- (base configuration)", "lenet32": "LeNet-5, 32px, no aug.",
              "lenet32_aug": "LeNet-5, 32px, aug.", "size32": "input 32px", "size64": "input 64px",
              "crop_warp": "warped crop", "width32": "width 32 (4x params)", "head_flatten": "flatten head",
              "sgd_lr1e-2": "SGD+Nesterov, lr 1e-2", "adam_lr3e-4": "Adam lr 3e-4",
              "no_reg": "no dropout, no L2", "no_bn": "no batch norm.", "aug0": "no augmentation",
              "aug2": "strong augmentation", "class_weight": "balanced class weights",
              "geom_fusion": "+ box geometry input"}
CLS_REFINE = {"flat": "flatten head (stage-1 best)", "flat_warp": "flatten + warped crop",
              "flat_warp_lightreg": "flatten + warp + light reg. (dropout 0.2, L2 1e-5)",
              "flat_warp_32": "flatten + warp + 32px input", "flat_warp_aug0": "flatten + warp, no augmentation",
              "flat_warp_geom": "flatten + warp + box geometry", "flat_warp_bnm09": "flatten + warp, BN momentum 0.9"}
REG_FACTOR = {"base": "-- (base configuration)", "fusion_none": "no class input", "fusion_early": "early class fusion",
              "head_gap": "GAP head", "loss_huber": "Huber loss", "loss_giou": "L1 + GIoU loss",
              "loss_mse_giou": "MSE + GIoU loss", "size48": "input 48px (3 blocks)", "width32": "width 32",
              "blocks3": "3 conv blocks", "adam_lr3e-4": "Adam lr 3e-4", "sgd_lr1e-2": "SGD+Nesterov, lr 1e-2",
              "no_aug": "no augmentation", "center_only": "centre only (2b)"}


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def fmt_time(s):
    return f"{s / 60:.1f}"


def write(name, txt):
    with open(os.path.join(ASSETS, name), "w") as f:
        f.write(txt)


def results(kind, group):
    out = {}
    for p in sorted(glob.glob(os.path.join(OUT_DIR, kind, group, "*", "result.json"))):
        r = load_json(p)
        out[r["name"]] = r
    return out


# ---------------------------------------------------------------------------------------
def dataset_tables():
    st = load_json(os.path.join(OUT_DIR, "stats", "dataset_stats.json"))
    rows = []
    for c, n in enumerate(CLASS_NAMES):
        rows.append(f"{n} & " + " & ".join(str(st[sp]["per_class"][c]) for sp in ["train", "valid", "test"])
                    + f" & {st['train']['median_box_px_per_class'][c]:.0f}\\\\")
    tot = " & ".join(str(st[sp]["objects"]) for sp in ["train", "valid", "test"])
    img = " & ".join(str(st[sp]["images"]) for sp in ["train", "valid", "test"])
    bg = " & ".join(str(st["prep_info"][sp]["background"]) for sp in ["train", "valid", "test"])
    rp = " & ".join(str(st["prep_info"][sp]["reg_patches"]) for sp in ["train", "valid", "test"])
    txt = (r"\begin{tabular}{lrrrr}\toprule Class & train & valid & test & median size [px]\\\midrule" + "\n"
           + "\n".join(rows) + r"\midrule" + f"\nObjects (total) & {tot} & \\\\\nImages & {img} & \\\\\n"
           f"Regression patches & {rp} & \\\\\nBackground windows & {bg} & \\\\\n" + r"\bottomrule\end{tabular}")
    write("tab_dataset.tex", txt)
    return st


def cls_tables():
    S = results("cls", "search")
    rows = []
    for n in CLS_FACTOR:  # stage 1
        if n not in S:
            continue
        r = S[n]
        rows.append(f"{esc(n)} & {CLS_FACTOR[n]} & {r['params'] / 1e3:.0f}k & {r['best_epoch']}/{r['epochs_run']} & "
                    f"{fmt_time(r['train_time_s'])} & {100 * r['valid']['accuracy']:.2f} & "
                    f"{100 * r['valid']['macro_f1']:.2f}\\\\")
    write("tab_cls_search.tex", r"\begin{tabular}{llrrrrr}\toprule Run & Change w.r.t. base & Params & Best/run ep. & "
          r"Time [min] & Val. acc. [\%] & Val. macro-F1 [\%]\\\midrule" + "\n" + "\n".join(rows)
          + r"\bottomrule\end{tabular}")
    # bar chart
    names = [n for n in CLS_FACTOR if n in S]
    if names:
        fig, ax = plt.subplots(figsize=(7.5, 3.0))
        v = [100 * S[n]["valid"]["macro_f1"] for n in names]
        ax.bar(range(len(names)), v, color=["C3" if n == "base" else "C0" for n in names])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=50, ha="right", fontsize=7)
        ax.set_ylim(max(0, min(v) - 5), min(100, max(v) + 2))
        ax.set_ylabel("valid macro-F1 [%]")
        ax.grid(axis="y", alpha=.3)
        plt.tight_layout()
        plt.savefig(os.path.join(ASSETS, "cls_search_bar.png"), dpi=160)
        plt.close(fig)
        sel = [n for n in ["base", "lenet32", "head_flatten", "crop_warp", "size32", "no_reg", "aug2", "sgd_lr1e-2"] if n in S]
        viz.plot_histories([S[n]["history"] for n in sel], sel, "val_accuracy",
                           os.path.join(ASSETS, "cls_search_curves.png"), "Validation accuracy (search runs)",
                           "valid accuracy")
        viz.plot_histories([S[n]["history"] for n in sel], sel, "loss",
                           os.path.join(ASSETS, "cls_search_loss.png"), "Training loss (search runs)", "train loss")
    R = results("cls", "refine")
    rows = []
    for n in CLS_REFINE:
        if n not in R:
            continue
        r = R[n]
        rows.append(f"{esc(n)} & {CLS_REFINE[n]} & {r['params'] / 1e3:.0f}k & {r['best_epoch']}/{r['epochs_run']} & "
                    f"{fmt_time(r['train_time_s'])} & {100 * r['valid']['accuracy']:.2f} & "
                    f"{100 * r['valid']['macro_f1']:.2f}\\\\")
    if rows:
        write("tab_cls_refine.tex", r"\begin{tabular}{llrrrrr}\toprule Run & Configuration & Params & Best/run ep. & "
              r"Time [min] & Val. acc. [\%] & Val. macro-F1 [\%]\\\midrule" + "\n" + "\n".join(rows)
              + r"\bottomrule\end{tabular}")
    # final
    F = results("cls", "final")
    hog = os.path.join(OUT_DIR, "cls", "hogsvm", "result.json")
    rows = []
    if os.path.exists(hog):
        h = load_json(hog)
        t = h["test"]
        rows.append(f"HOG+colour + linear SVM (C={h['best_C']:g}) & {h['feat_dim']} feat. & -- & "
                    f"{fmt_time(h['train_time_s'])} & {100 * t['accuracy']:.2f} & {100 * t['macro_f1']:.2f} & "
                    f"{100 * t['weighted_f1']:.2f} & {t['infer_ms_per_sample']:.3f}\\\\")
    label = {"lenet": "LeNet-5 (32px)", "soccernet_best": "SoccerNet (selected config.)",
             "mobilenet_frozen": "MobileNetV2 ImageNet, frozen", "mobilenet_ft": "MobileNetV2 ImageNet, fine-tuned"}
    for n in ["lenet", "soccernet_best", "mobilenet_frozen", "mobilenet_ft"]:
        if n not in F:
            continue
        r, t = F[n], F[n]["test"]
        rows.append(f"{label[n]} & {r['params'] / 1e3:.0f}k & {r['best_epoch']}/{r['epochs_run']} & "
                    f"{fmt_time(r['train_time_s'])} & {100 * t['accuracy']:.2f} & {100 * t['macro_f1']:.2f} & "
                    f"{100 * t['weighted_f1']:.2f} & {t['infer_ms_per_sample']:.3f}\\\\")
    ens = [n for n in ["soccernet_best", "mobilenet_ft", "lenet"] if n in F]
    if len(ens) >= 2:
        from sklearn.metrics import accuracy_score, f1_score
        P = np.mean([np.load(os.path.join(OUT_DIR, "cls", "final", n, "test_probs.npy")) for n in ens], 0)
        yt = np.load(os.path.join(PREP_DIR, "test", "cls_y.npy"))
        yp = P.argmax(1)
        tt = sum(F[n]["train_time_s"] for n in ens)
        inf = sum(F[n]["test"]["infer_ms_per_sample"] for n in ens)
        rows.append(f"Ensemble (mean prob.) of {len(ens)} models & {sum(F[n]['params'] for n in ens) / 1e3:.0f}k & -- & "
                    f"{fmt_time(tt)} & {100 * accuracy_score(yt, yp):.2f} & {100 * f1_score(yt, yp, average='macro'):.2f} & "
                    f"{100 * f1_score(yt, yp, average='weighted'):.2f} & {inf:.3f}\\\\")
    write("tab_cls_final.tex", r"\begin{tabular}{lrrrrrrr}\toprule Model & Params & Best/run ep. & Train [min] & "
          r"Acc. [\%] & Macro-F1 [\%] & W.-F1 [\%] & Inf. [ms/img]\\\midrule" + "\n" + "\n".join(rows)
          + r"\bottomrule\end{tabular}")
    best = F.get("soccernet_best")
    if best:
        rep = best["test"]["report"]
        rows = [f"{n} & {100 * rep[n]['precision']:.1f} & {100 * rep[n]['recall']:.1f} & "
                f"{100 * rep[n]['f1-score']:.1f} & {int(rep[n]['support'])}\\\\" for n in CLASS_NAMES]
        cmp_rows = []
        for n in CLASS_NAMES:
            extra = []
            for m in ["lenet", "mobilenet_ft"]:
                extra.append(f"{100 * F[m]['test']['report'][n]['f1-score']:.1f}" if m in F else "--")
            if os.path.exists(hog):
                extra.append(f"{100 * load_json(hog)['test']['report'][n]['f1-score']:.1f}")
            cmp_rows.append(" & ".join(extra))
        rows = [r[:-2] + " & " + c + r"\\" for r, c in zip(rows, cmp_rows)]
        write("tab_cls_perclass.tex", r"\begin{tabular}{lrrrr|rrr}\toprule & \multicolumn{4}{c|}{SoccerNet (selected)} & "
              r"\multicolumn{3}{c}{F1 of other models [\%]}\\ Class & P [\%] & R [\%] & F1 [\%] & support & LeNet-5 & "
              r"MobileNetV2-ft & HOG+SVM\\\midrule" + "\n" + "\n".join(rows) + r"\bottomrule\end{tabular}")
        viz.plot_confusion(best["test"]["confusion"], os.path.join(ASSETS, "cls_confusion.png"),
                           title="SoccerNet - test set (row-normalised)")
        hs = [F[n]["history"] for n in ["lenet", "soccernet_best", "mobilenet_ft"] if n in F]
        ls = [n for n in ["lenet", "soccernet_best", "mobilenet_ft"] if n in F]
        viz.plot_histories(hs, ls, "val_accuracy", os.path.join(ASSETS, "cls_final_curves.png"),
                           "Final models: validation accuracy", "valid accuracy")
        # examples of misclassified test crops
        P = np.load(os.path.join(OUT_DIR, "cls", "final", "soccernet_best", "test_probs.npy"))
        yt = np.load(os.path.join(PREP_DIR, "test", "cls_y.npy"))
        crop = best["cfg"]["crop"]
        X = np.load(os.path.join(PREP_DIR, "test", f"cls_X_{crop}.npy"), mmap_mode="r")
        err = np.flatnonzero(P.argmax(1) != yt)
        rng = np.random.default_rng(0)
        pick = rng.choice(err, size=min(18, len(err)), replace=False)
        fig, axes = plt.subplots(2, 9, figsize=(11, 3.0))
        for a, i in zip(axes.ravel(), pick):
            a.imshow(X[i])
            a.set_title(f"{CLASS_NAMES[yt[i]][:7]}\n-> {CLASS_NAMES[P[i].argmax()][:7]} {P[i].max():.2f}", fontsize=6.5)
        for a in axes.ravel():
            a.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(ASSETS, "cls_errors.png"), dpi=160)
        plt.close(fig)
        # most frequent confusions
        cm = np.array(best["test"]["confusion"])
        conf = [(cm[i, j], CLASS_NAMES[i], CLASS_NAMES[j]) for i in range(7) for j in range(7) if i != j and cm[i, j]]
        conf.sort(reverse=True)
        n = cm.sum()
        write("tab_cls_confusions.tex", r"\begin{tabular}{llrr}\toprule True & Predicted & errors & \% of test\\\midrule"
              + "\n" + "\n".join(f"{a} & {b} & {c} & {100 * c / n:.2f}\\\\" for c, a, b in conf[:6])
              + r"\bottomrule\end{tabular}")
    return S, F


def reg_tables():
    S = results("reg", "search")
    rows = []
    for n in REG_FACTOR:
        if n not in S:
            continue
        r, v = S[n], S[n]["valid"]
        iou = f"{v['iou_mean']:.3f} & {100 * v['iou_gt_0.5']:.1f}" if "iou_mean" in v else "-- & --"
        rows.append(f"{esc(n)} & {REG_FACTOR[n]} & {r['params'] / 1e3:.0f}k & {r['best_epoch']}/{r['epochs_run']} & "
                    f"{fmt_time(r['train_time_s'])} & {iou} & {v['center_mae_px']:.2f}\\\\")
    write("tab_reg_search.tex", r"\begin{tabular}{llrrrrrr}\toprule Run & Change w.r.t. base & Params & Best/run ep. & "
          r"Time [min] & mean IoU & IoU$>$0.5 [\%] & centre MAE [px]\\\midrule" + "\n" + "\n".join(rows)
          + r"\bottomrule\end{tabular}")
    RF = results("reg", "refine")
    rlab = {"mse_giou": "late fusion + MSE+GIoU", "early_mse_giou": "early fusion + MSE+GIoU"}
    rows = []
    for n in rlab:
        if n in RF:
            r, v = RF[n], RF[n]["valid"]
            rows.append(f"{esc(n)} & {rlab[n]} & {r['params'] / 1e3:.0f}k & {r['best_epoch']}/{r['epochs_run']} & "
                        f"{fmt_time(r['train_time_s'])} & {v['iou_mean']:.3f} & {100 * v['iou_gt_0.5']:.1f} & "
                        f"{v['center_mae_px']:.2f}\\\\")
    if rows:
        write("tab_reg_refine.tex", r"\begin{tabular}{llrrrrrr}\toprule Run & Configuration & Params & Best/run ep. & "
              r"Time [min] & mean IoU & IoU$>$0.5 [\%] & centre MAE [px]\\\midrule" + "\n" + "\n".join(rows)
              + r"\bottomrule\end{tabular}")
    sel = [n for n in ["base", "fusion_none", "fusion_early", "loss_giou", "loss_mse_giou", "head_gap"] if n in S]
    if sel:
        viz.plot_histories([S[n]["history"] for n in sel], sel, "val_iou", os.path.join(ASSETS, "reg_search_curves.png"),
                           "Validation mean IoU (search runs)", "valid IoU")
    F = results("reg", "final")
    B = load_json(os.path.join(OUT_DIR, "reg", "baseline", "result.json"))
    rows = []

    def row(label, m, r=None):
        iou = (f"{m['iou_mean']:.3f} & {m['iou_median']:.3f} & {100 * m['iou_gt_0.5']:.1f} & {100 * m['iou_gt_0.75']:.1f}"
               if "iou_mean" in m else "-- & -- & -- & --")
        box = f"{m['box_mae_px']:.2f}" if "box_mae_px" in m else "--"
        tt = fmt_time(r["train_time_s"]) if r else "--"
        return (f"{label} & {iou} & {m['center_mae_px']:.2f} & {m['center_mse_px2']:.0f} & "
                f"{m['center_dist_median_px']:.2f} & {box} & {tt}\\\\")
    rows.append(row("Prior: class-mean box", B["test"]["class_mean_box"]))
    lab = {"best_box": "CNN + class (selected), box (2a)", "best_box_no_class": "CNN without class, box (2a)",
           "best_center": "CNN + class, centre only (2b)"}
    for n in ["best_box_no_class", "best_box", "best_center"]:
        if n in F:
            rows.append(row(lab[n], F[n]["test"], F[n]))
    write("tab_reg_final.tex", r"\begin{tabular}{lrrrrrrrrr}\toprule Model & mean IoU & med. IoU & IoU$>$.5 [\%] & "
          r"IoU$>$.75 [\%] & c-MAE [px] & c-MSE [px$^2$] & med. c-dist [px] & box MAE [px] & Train [min]\\\midrule"
          + "\n" + "\n".join(rows) + r"\bottomrule\end{tabular}")
    if "best_box" in F:
        pc = F["best_box"]["test"]["per_class"]
        pcc = F.get("best_center", {}).get("test", {}).get("per_class", {})
        pb = B["test"]["class_mean_box"]["per_class"]
        rows = []
        for n in CLASS_NAMES:
            if n not in pc:
                continue
            cc = f"{pcc[n]['center_mae_px']:.2f}" if n in pcc else "--"
            rows.append(f"{n} & {pc[n]['n']} & {pb[n]['iou_mean']:.3f} & {pc[n]['iou_mean']:.3f} & "
                        f"{100 * pc[n]['iou_gt_0.5']:.1f} & {pb[n]['center_mae_px']:.2f} & "
                        f"{pc[n]['center_mae_px']:.2f} & {cc}\\\\")
        write("tab_reg_perclass.tex", r"\begin{tabular}{lrrrrrrr}\toprule & & \multicolumn{3}{c}{IoU} & "
              r"\multicolumn{3}{c}{centre MAE [px]}\\ Class & n & prior & selected (2a) & $>$0.5 [\%] & prior & "
              r"box model (2a) & centre model (2b)\\\midrule" + "\n" + "\n".join(rows) + r"\bottomrule\end{tabular}")
        # qualitative examples
        pred = np.load(os.path.join(OUT_DIR, "reg", "final", "best_box", "test_pred.npy"))
        from data import cxcywh_to_xywh
        pxy = cxcywh_to_xywh(pred)
        y = np.load(os.path.join(PREP_DIR, "test", "reg_y.npy"))
        rng = np.random.default_rng(3)
        idx = np.concatenate([rng.choice(np.flatnonzero(y == c), size=min(4, (y == c).sum()), replace=False)
                              for c in range(7) if (y == c).any()])
        viz.mosaic_reg("test", out=os.path.join(ASSETS, "reg_examples.png"), pred=pxy, idx=idx[:28],
                       title="Test patches: ground truth (green) vs prediction (red, dashed)")
        hs = [F[n]["history"] for n in ["best_box_no_class", "best_box"] if n in F]
        viz.plot_histories(hs, [n for n in ["best_box_no_class", "best_box"] if n in F], "val_iou",
                           os.path.join(ASSETS, "reg_final_curves.png"), "Final models: validation mean IoU", "valid IoU")
        # IoU distribution
        from common import iou_xywh
        T = np.load(os.path.join(PREP_DIR, "test", "reg_t.npy"))
        iou = iou_xywh(pxy, T)
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        ax.hist(iou, bins=40, color="C0")
        ax.axvline(0.5, color="k", ls="--", lw=1)
        ax.set_xlabel("IoU (test patches)")
        ax.set_ylabel("count")
        plt.tight_layout()
        plt.savefig(os.path.join(ASSETS, "reg_iou_hist.png"), dpi=160)
        plt.close(fig)
    return S, F, B


def _det_eval(dets, n_gt):
    from predict_t2 import average_precision
    ap = {CLASS_NAMES[k]: average_precision(dets[dets[:, 0] == k, 1], dets[dets[:, 0] == k, 2], n_gt[k])
          for k in range(7)}
    grid = []
    for thr in np.round(np.concatenate([np.arange(0.3, 0.9, 0.05), np.arange(0.9, 0.995, 0.01)]), 2):
        d = dets[dets[:, 1] >= thr]
        tp = d[:, 2].sum()
        p, r = tp / max(len(d), 1), tp / max(n_gt.sum(), 1)
        pc = {CLASS_NAMES[k]: (float(d[d[:, 0] == k, 2].sum() / max((d[:, 0] == k).sum(), 1)),
                               float(d[d[:, 0] == k, 2].sum() / max(n_gt[k], 1))) for k in range(7)}
        grid.append({"thr": float(thr), "precision": float(p), "recall": float(r),
                     "f1": float(2 * p * r / max(p + r, 1e-9)), "n_det": int(len(d)), "per_class": pc})
    return {"AP": ap, "mAP": float(np.nanmean(list(ap.values()))), "grid": grid,
            "best": max(grid, key=lambda g: g["f1"])}


def det_tables():
    D = {}
    for sp in ["valid", "test"]:
        p = os.path.join(OUT_DIR, "t2", f"hsl_{sp}_detections.npz")
        if os.path.exists(p):
            D[sp] = np.load(p)
    if len(D) < 2:
        return None
    ev = {sp: {"raw": _det_eval(D[sp]["raw"], D[sp]["n_gt"]), "field": _det_eval(D[sp]["field"], D[sp]["n_gt"])}
          for sp in D}
    # hybrid: field prior only for the classes where it improves the VALID AP
    use_field = [k for k in range(7) if ev["valid"]["field"]["AP"][CLASS_NAMES[k]] > ev["valid"]["raw"]["AP"][CLASS_NAMES[k]]]
    for sp in D:
        r, f = D[sp]["raw"], D[sp]["field"]
        hyb = np.concatenate([f[np.isin(f[:, 0], use_field)], r[~np.isin(r[:, 0], use_field)]])
        ev[sp]["hybrid"] = _det_eval(hyb, D[sp]["n_gt"])
    final = max(["raw", "field", "hybrid"], key=lambda v: ev["valid"][v]["best"]["f1"])
    thr = ev["valid"][final]["best"]["thr"]
    at = next(g for g in ev["test"][final]["grid"] if abs(g["thr"] - thr) < 1e-6)
    n_gt = D["test"]["n_gt"]
    rows = []
    for k, n in enumerate(CLASS_NAMES):
        p, r = at["per_class"][n]
        rows.append(f"{n} & {int(n_gt[k])} & {100 * ev['test']['raw']['AP'][n]:.1f} & {100 * ev['test']['field']['AP'][n]:.1f} & "
                    f"{100 * ev['test']['hybrid']['AP'][n]:.1f} & {100 * p:.1f} & {100 * r:.1f}\\\\")
    tot = (f"all & {int(n_gt.sum())} & {100 * ev['test']['raw']['mAP']:.1f} & {100 * ev['test']['field']['mAP']:.1f} & "
           f"{100 * ev['test']['hybrid']['mAP']:.1f} & {100 * at['precision']:.1f} & {100 * at['recall']:.1f}\\\\")
    write("tab_det.tex", r"\begin{tabular}{lrrrrrr}\toprule & & \multicolumn{3}{c}{AP@0.5 [\%]} & "
          r"\multicolumn{2}{c}{" + f"{final}, thr. {thr:.2f}" + r"}\\ Class & GT & raw & field prior & hybrid & P [\%] & R [\%]\\\midrule"
          + "\n" + "\n".join(rows) + r"\midrule" + "\n" + tot + "\n" + r"\bottomrule\end{tabular}")
    js = {sp: load_json(os.path.join(OUT_DIR, "t2", f"hsl_{sp}_detection_eval.json")) for sp in D}
    summ = {"final_variant": final, "threshold": thr, "field_classes": [CLASS_NAMES[k] for k in use_field],
            "test_at_thr": {k: at[k] for k in ["precision", "recall", "f1", "n_det"]},
            "mAP": {sp: {v: ev[sp][v]["mAP"] for v in ev[sp]} for sp in ev},
            "best_f1_valid": {v: ev["valid"][v]["best"] for v in ev["valid"]},
            "sec_per_image": js["test"]["sec_per_image"], "n_images": {sp: js[sp]["n_images"] for sp in js}}
    for v in summ["best_f1_valid"]:
        summ["best_f1_valid"][v] = {k: summ["best_f1_valid"][v][k] for k in ["thr", "precision", "recall", "f1"]}
    from common import save_json
    save_json(summ, os.path.join(ASSETS, "det_summary.json"))
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for sp in ["valid", "test"]:
        for v, ls in [("raw", "--"), (final, "-")] if final != "raw" else [("raw", "-")]:
            g = ev[sp][v]["grid"]
            ax.plot([x["recall"] for x in g], [x["precision"] for x in g], ls, marker="o", ms=2.5, label=f"{sp}, {v}")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    ax.set_title("Auto-labeller P/R vs score threshold (IoU 0.5)", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS, "det_pr.png"), dpi=160)
    plt.close(fig)
    return summ


def layer_table(model_path, fname, caption_rows=None):
    import tensorflow as tf
    m = tf.keras.models.load_model(model_path, compile=False)
    rows = []

    def add(layer, prefix=""):
        if isinstance(layer, tf.keras.Model) and layer.name not in ("augment",) and len(layer.layers) > 30:
            rows.append(f"{esc(prefix + layer.name)} & {esc(type(layer).__name__)} (pre-trained, "
                        f"{len(layer.layers)} layers) & {esc(str(layer.output.shape))} & {layer.count_params():,}\\\\")
            return
        try:
            shape = str(layer.output.shape)
        except Exception:
            shape = "--"
        cfg = layer.get_config()
        det = ""
        if "filters" in cfg:
            det = f"{cfg['filters']}@{cfg['kernel_size'][0]}x{cfg['kernel_size'][1]}, s{cfg['strides'][0]}, {cfg['padding']}"
            if cfg.get("activation") not in (None, "linear"):
                det += f", {cfg['activation']}"
        elif "units" in cfg:
            det = f"{cfg['units']} units, {cfg.get('activation')}"
        elif "rate" in cfg:
            det = f"rate {cfg['rate']}"
        elif "pool_size" in cfg:
            det = f"{cfg['pool_size'][0]}x{cfg['pool_size'][1]}"
        elif isinstance(layer, tf.keras.Sequential):
            det = ", ".join(type(l).__name__.replace("Random", "") for l in layer.layers)
        rows.append(f"{esc(prefix + layer.name)} & {esc(type(layer).__name__)}{' (' + esc(det) + ')' if det else ''} & "
                    f"{esc(shape)} & {layer.count_params():,}\\\\")
    for layer in m.layers:
        add(layer)
    write(fname, r"\begin{tabular}{lllr}\toprule Layer & Type (configuration) & Output shape & Params\\\midrule" + "\n"
          + "\n".join(rows) + r"\midrule" + f"\nTotal & & & {m.count_params():,}\\\\" + r"\bottomrule\end{tabular}")


if __name__ == "__main__":
    ensure_dir(ASSETS)
    for f in ["class_distribution.png", "cls_samples.png", "reg_samples.png"]:
        p = os.path.join(OUT_DIR, "stats", f)
        if os.path.exists(p):
            os.system(f'cp "{p}" "{ASSETS}/"')
    dataset_tables()
    cls_tables()
    reg_tables()
    det_tables()
    for kind, group, name, fn in [("cls", "final", "soccernet_best", "layers_soccernet.tex"),
                                  ("cls", "final", "lenet", "layers_lenet.tex"),
                                  ("cls", "final", "mobilenet_ft", "layers_mobilenet.tex"),
                                  ("reg", "final", "best_box", "layers_regressor.tex"),
                                  ("cls", "detector", "detector8", "layers_detector.tex")]:
        p = os.path.join(OUT_DIR, kind, group, name, "model.keras")
        if os.path.exists(p):
            layer_table(p, fn)
    print("assets written to", ASSETS)
