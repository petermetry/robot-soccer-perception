# Code

Classification and bounding-box regression on HSLVision, and auto-labelling of Booster T2 images.
TensorFlow/Keras 2.21 (CPU), scikit-learn, NumPy, Pillow, Matplotlib. The dataset is not included.

## 1. Data
```
pip install datasets pyarrow pillow
python export_hslvision.py --out ../data/raw      # 640-px copy of HSLVision + ImageNet weights (~0.44 GB)
```

## 2. Experiments (from this folder)
```
bash run_all.sh            # full pipeline, or the single steps:
python prepare_data.py     # crops, random regression patches, background windows
python train_cls.py --group search|refine|hogsvm|final|detector
python train_reg.py --group baseline|search|refine|final
python predict_t2.py --eval_hsl 120 --eval_split test --final_thr 0.3
python summarize.py        # tables and figures
```
Outputs (models, histories, metrics as JSON) are written to `../out`.

## 3. Auto-labelling of T2 images through Label Studio
Set `LS_URL` to the Label Studio server. The script asks for an access token. A batch `b` is the 50 tasks
`(b-1)*50+1 ... b*50`; the labels in `T2_labels/` are for tasks 1051-1100.
```
export LS_URL=https://<your-label-studio-server>
python t2_labelstudio.py download --batch 22 --out t2_batch
python predict_t2.py --images t2_batch/images --out ../out/t2/batch --max_images 60 \
       --cls_model models/detector8 --reg_model models/regressor             # 640-px resize, field prior, thr 0.93
python t2_labelstudio.py makepreds --tasks t2_batch/tasks.json --labels ../out/t2/batch/t2_labels.json \
       --out t2_preds --hsl_out T2_labels_HSLVision.json
python t2_labelstudio.py upload --preds t2_preds --commit                      # predictions as annotations
python eval_t2.py --batch_dir t2_batch --pred_dir ../out/t2/batch --assets ../out/figures
```
`T2_labels/` holds the auto-labels in HSLVision format (`T2_labels_HSLVision.json`) and one
`<task_id>_pred.json` per task in Label Studio format. `T2_labels/t2_corrected/` and
`T2_corrected_tasks_1051-1060_HSLVision.json` hold reference labels for tasks 1051-1060, made by correcting the
auto-labels box by box on up-scaled images; they are not independent ground truth.
`models/` contains the trained final models used by `predict_t2.py`
(`--cls_model models/detector8 --reg_model models/regressor`).
