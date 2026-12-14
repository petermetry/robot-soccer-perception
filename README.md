# Robot soccer perception on HSLVision

Object classification and bounding-box regression for humanoid soccer robots, trained on the
[HSLVision](https://huggingface.co/datasets/whirlwind-ams/hslvision) dataset (whIRLwind Amsterdam, CC BY 4.0;
6,068 images, 65,268 objects, 7 classes: ball, goalpost, robot, L-, T- and X-intersection, penalty mark).
The two models are then combined into a sliding-window auto-labeller for images from a different robot camera,
the Booster T2, with labels written in the HSLVision annotation format.

![Auto-labeller on HSLVision test images](figures/det_examples.png)
*The final auto-labeller on four random HSLVision test images (detections with score of at least 0.93; ground truth
as white dotted boxes). All example images in this README come from HSLVision (CC BY 4.0).*

## Tasks

1. **Classification**: given an image and the bounding box of an object, predict its class.
2. **Regression**: given a loosely cropped patch around an object and its class, predict the bounding box and the
   centre of the object.
3. **Auto-labelling**: find and label all the objects in new images, with no boxes given.

## Method

Images are resized once to at most 640 px on the longer side; every pixel error below is converted back to the
original resolution.

![Objects per class and object size](figures/class_distribution.png)
*Objects per class and split (left) and object size max(w, h) in original pixels on the training split (right, log
scale). Line intersections dominate, and the median goalpost or robot is about three times larger than the other objects.*

For classification, each object is cut out with 15% context, either as a square crop or stretched to a square
(the final model uses the stretched crop), and resized to 32, 48 or 64 px. I
compared a linear SVM on HOG and colour-histogram features, LeNet-5, a small VGG-style CNN (SoccerNet, 369k
parameters), MobileNetV2 transfer learning (frozen and fine-tuned) and an ensemble of the three CNNs. The largest
single gain came from flattening the last feature map instead of global average pooling (+12 points of macro-F1 in
the search): line intersections share the same local patterns and differ only in where they sit in the crop.

![Classification search](figures/cls_search_bar.png)
*First search stage: validation macro-F1 of each run, one change at a time from the base configuration (red).
`head_flatten` is the flattened feature map.*

For regression, each object gets a random square patch whose side is 1.5 to 3 times the object's longest side,
with the object at a random position inside it. The regressor is a CNN of four VGG blocks with a sigmoid output
for (cx, cy, w, h). The class enters either late (concatenated to the dense features) or early (7 one-hot planes
stacked with the RGB channels), and the losses compared were MSE, Huber, L1+GIoU and MSE+GIoU. Early fusion and
the MSE+GIoU loss each gave a large gain, and the gains add up.

| Classification inputs | Regression inputs |
|---|---|
| ![Classification crops](figures/cls_samples.png) | ![Regression patches](figures/reg_samples.png) |

*Left: square context crop and stretched crop for six random training objects per class. Right: random regression
patches with the target box in green; black areas are zero padding outside the image.*

Hyper-parameters were chosen on the validation split in two stages (one factor at a time on 15,000 samples, then
combinations of the useful changes); the final models were trained on the full training set and evaluated once on
the test split.

The auto-labeller scans each image with square windows at multiple scales, scores them with an 8-class version of
the classifier (7 classes + background), refines the boxes of likely objects with the class-conditioned regressor,
re-classifies the refined crop, and applies non-maximum suppression and a score threshold tuned on validation. A
green-field mask removes balls and penalty marks detected off the field.

## Results (test split)

| Task | Model | Result |
|---|---|---|
| Classification | SoccerNet (VGG-style CNN, 369k parameters) | 99.24% accuracy, 99.15% macro-F1 |
| | Ensemble of three CNNs | 99.35% macro-F1 |
| | MobileNetV2, fine-tuned / frozen | 98.4% / 94.5% macro-F1 |
| | LeNet-5 | 96.6% macro-F1 |
| | HOG + colour histograms + linear SVM | 91.6% macro-F1 |
| Regression (box) | CNN with early class fusion, MSE+GIoU loss | mean IoU 0.636, 79.3% of boxes above IoU 0.5 |
| Regression (centre) | same model | centre MAE 6.6 px (class-mean prior: 28.6 px) |
| Auto-labelling | sliding-window detector on 120 HSLVision images | 49.6% mAP@0.5, precision 57.2%, recall 53.1% |

| Classifier confusion matrix (test) | Regressor IoU on the test patches |
|---|---|
| ![Confusion matrix](figures/cls_confusion.png) | ![IoU histogram](figures/reg_iou_hist.png) |

*Left: SoccerNet on the test split, row-normalised. Right: IoU of the final box model, with IoU 0.5 dashed; the bar
at zero holds boxes that miss the object entirely.*

![Misclassified test crops](figures/cls_errors.png)
*A random sample of the misclassified test crops (true class, then predicted class and confidence). Most are blurred
or show little more than grass.*

![Regression examples](figures/reg_examples.png)
*Four random test patches per class: ground truth (green) and prediction of the final box model (red, dashed).*

Balls, penalty marks and intersections are localised well (IoU 0.66 to 0.79). Goalposts (0.45) and robots (0.56)
are harder: they are large, thin or truncated, and a patch often holds several of them.

![Auto-labeller precision and recall](figures/det_pr.png)
*Auto-labeller precision against recall at IoU 0.5, for score thresholds from 0.3 to 0.99. Raw is the detector alone;
the hybrid variant, used in the final auto-labeller, applies the green-field mask to balls and penalty marks.*

On 50 Booster T2 images the auto-labeller found 244 objects. Against reference labels for ten of them its precision
is 30% and its recall 15% at IoU 0.5. The T2 camera is low and wide-angle, so nearby field lines are large and
distorted, and the close-up turf produces bright blobs; both are far from the HSLVision images the models were
trained on. Fine-tuning on labelled T2 images would be the next step.

Everything was trained on a 2-core CPU without a GPU: about 48 min for the final classifier and 52 min for each
final regressor.

## Repository layout

- `figures/`: the figures shown above.
- `code/`: data export, pre-processing, models, training, evaluation and auto-labelling scripts (see
  [`code/README.md`](code/README.md) for the commands, or run `code/run_all.sh`).
- `code/models/`: the trained final models (classifier, 8-class detector, box and centre regressors).
- `code/results/`: summary metrics as JSON.
- `code/T2_labels/`: auto-labels of 50 Booster T2 images in HSLVision and Label Studio formats, and reference
  labels for ten of them.

The dataset is not included. `code/export_hslvision.py` streams HSLVision from Hugging Face and writes a 640 px copy
(about 0.44 GB) to `data/raw/`; outputs go to `out/`.

## Requirements

Python 3.10+, TensorFlow 2.21 / Keras 3 (CPU is enough), scikit-learn, NumPy, Pillow, Matplotlib, and
`datasets` + `pyarrow` for the export.
