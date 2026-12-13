#!/usr/bin/env bash
# Full pipeline (robot soccer perception on HSLVision). Run from the code/ folder.
# Expects the compact HSLVision export (export_hslvision.py) in ../data/raw
# (override with HSL_RAW=...). Outputs go to ../out (HSL_OUT=...).
# Set RESUME=1 to skip the runs that are already finished.
set -e
export TF_CPP_MIN_LOG_LEVEL=2

python prepare_data.py                    # crops, regression patches, background windows
python dataset_stats.py                   # statistics + sample figures

# Classification
python train_cls.py --group search        # stage 1: one-factor-at-a-time search (valid split)
python train_cls.py --group refine        # stage 2: combinations of the useful changes
python train_cls.py --group hogsvm        # classical baseline
python train_cls.py --group final         # best config + LeNet + MobileNetV2 on the full train set, test evaluation

# Regression
python train_reg.py --group baseline      # non-learned reference (class-mean box)
python train_reg.py --group search        # stage 1 (valid split)
python train_reg.py --group refine        # stage 2
python train_reg.py --group final         # box (2a) and centre (2b) models, test evaluation

# Auto-labeller (sliding-window detector built from the classifier and the regressor)
python train_cls.py --group detector      # 7 classes + background, square crops
python predict_t2.py --eval_hsl 60 --eval_split valid --final_thr 0.3   # choose field prior and threshold
python predict_t2.py --eval_hsl 120 --eval_split test --final_thr 0.3   # detection quality
python summarize.py                       # tables and figures for the report
python make_det_figure.py

# T2 batch (see README): download from Label Studio, auto-label, upload predictions
# python t2_labelstudio.py download --token $LS_TOKEN --batch <batch> --out ../data/t2_batch
# python predict_t2.py --images ../data/t2_batch/images --out ../out/t2 --max_images 50
# python t2_labelstudio.py upload --token $LS_TOKEN --tasks ../data/t2_batch/tasks.json --labels ../out/t2/t2_labels_with_scores.json --commit
