"""
Keras model definitions (TensorFlow backend): LeNet-5, a VGG-style CNN, MobileNetV2 transfer
learning and the class-conditioned box regressor.
"""
import os

import tensorflow as tf
from tensorflow.keras import Input, Model, layers as L, optimizers, regularizers

from common import NUM_CLASSES, WEIGHTS_DIR


# --------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------
def augmentation_block(level, name="augment"):
    """Data augmentation layers (active only during training)."""
    if level == 0:
        return None
    lays = [L.RandomFlip("horizontal"), L.RandomRotation(0.03 if level == 1 else 0.06),
            L.RandomZoom(0.08 if level == 1 else 0.15)]
    if level >= 2:
        lays += [L.RandomTranslation(0.06, 0.06), L.RandomContrast(0.25), L.RandomBrightness(0.15, value_range=(0, 1))]
    return tf.keras.Sequential(lays, name=name)


def conv_bn_relu(x, filters, l2, bn=True, k=3, name=None, bn_momentum=0.99):
    reg = regularizers.l2(l2) if l2 > 0 else None
    x = L.Conv2D(filters, k, padding="same", use_bias=not bn, kernel_regularizer=reg, name=name)(x)
    if bn:
        x = L.BatchNormalization(momentum=bn_momentum)(x)
    return L.ReLU()(x)


def vgg_backbone(x, width=16, blocks=3, convs_per_block=2, l2=1e-4, bn=True, bn_momentum=0.99):
    """Small VGG-style feature extractor: [conv3x3-BN-ReLU] x n + maxpool, width doubling."""
    for b in range(blocks):
        for c in range(convs_per_block):
            x = conv_bn_relu(x, width * 2 ** b, l2, bn, name=f"b{b + 1}_conv{c + 1}", bn_momentum=bn_momentum)
        x = L.MaxPooling2D(2, name=f"b{b + 1}_pool")(x)
    return x


def make_optimizer(name, lr):
    if name == "adam":
        return optimizers.Adam(learning_rate=lr)
    if name == "sgd":
        return optimizers.SGD(learning_rate=lr, momentum=0.9, nesterov=True)
    if name == "rmsprop":
        return optimizers.RMSprop(learning_rate=lr)
    raise ValueError(name)


# --------------------------------------------------------------------------
# Classification models
# --------------------------------------------------------------------------
def lenet(input_shape, num_classes=NUM_CLASSES, aug=0, **_):
    """LeNet-5 (tanh, average pooling)."""
    inp = Input(input_shape, name="image")
    x = L.Rescaling(1 / 255.0)(inp)
    a = augmentation_block(aug)
    if a is not None:
        x = a(x)
    x = L.Conv2D(6, 5, padding="same", activation="tanh", name="C1")(x)
    x = L.AveragePooling2D(2, name="S2")(x)
    x = L.Conv2D(16, 5, activation="tanh", name="C3")(x)
    x = L.AveragePooling2D(2, name="S4")(x)
    x = L.Conv2D(120, 5, activation="tanh", name="C5")(x)
    x = L.Flatten()(x)
    x = L.Dense(84, activation="tanh", name="F6")(x)
    out = L.Dense(num_classes, activation="softmax", name="output")(x)
    return Model(inp, out, name="LeNet5")


def soccernet(input_shape, num_classes=NUM_CLASSES, width=16, blocks=3, dense=128, dropout=0.4,
              l2=1e-4, bn=True, aug=1, head="gap", n_geom=0, bn_momentum=0.99, **_):
    """Our CNN: VGG-style backbone + (GAP | flatten) + dense head.
    Optionally fuses box-geometry features (late fusion) - the box is part of the input."""
    inp = Input(input_shape, name="image")
    x = L.Rescaling(1 / 255.0)(inp)
    a = augmentation_block(aug)
    if a is not None:
        x = a(x)
    x = vgg_backbone(x, width, blocks, 2, l2, bn, bn_momentum)
    x = L.GlobalAveragePooling2D()(x) if head == "gap" else L.Flatten()(x)
    inputs = [inp]
    if n_geom:
        g_in = Input((n_geom,), name="geom")
        inputs.append(g_in)
        g = L.Dense(16, activation="relu")(g_in)
        x = L.Concatenate()([x, g])
    x = L.Dropout(dropout)(x)
    x = L.Dense(dense, activation="relu", kernel_regularizer=regularizers.l2(l2) if l2 else None)(x)
    x = L.Dropout(dropout)(x)
    out = L.Dense(num_classes, activation="softmax", name="output")(x)
    return Model(inputs if len(inputs) > 1 else inp, out, name="SoccerNet")


def mobilenet_transfer(input_shape, num_classes=NUM_CLASSES, dropout=0.3, aug=1, trainable_from=None,
                       weights_file=None, dense=128, **_):
    """Transfer learning from ImageNet (MobileNetV2). The pretrained backbone is frozen
    except the layers from `trainable_from` on (fine-tuning)."""
    inp = Input(input_shape, name="image")
    x = inp
    a = augmentation_block(aug)
    if a is not None:
        x = L.Rescaling(1 / 255.0)(x)
        x = a(x)
        x = L.Rescaling(255.0)(x)
    x = L.Rescaling(1 / 127.5, offset=-1.0)(x)  # MobileNetV2 preprocessing -> [-1, 1]
    if weights_file is None:
        # ImageNet weights exist for 96..224 px inputs; the convolutional weights do not depend on the input
        # size, so for smaller crops the 96-px weights are used
        weights_file = os.path.join(WEIGHTS_DIR, f"mobilenet_v2_1.0_{max(96, input_shape[0])}_notop.h5")
    base = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights=None)
    base.load_weights(weights_file)
    trainable = False
    for layer in base.layers:
        if trainable_from is not None and layer.name.startswith(trainable_from):
            trainable = True
        layer.trainable = trainable and not isinstance(layer, L.BatchNormalization)
    x = base(x, training=False)  # keep BN statistics frozen
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(dropout)(x)
    x = L.Dense(dense, activation="relu")(x)
    x = L.Dropout(dropout)(x)
    out = L.Dense(num_classes, activation="softmax", name="output")(x)
    return Model(inp, out, name="MobileNetV2-transfer")


# --------------------------------------------------------------------------
# Regression models (bounding box from patch + class)
# --------------------------------------------------------------------------
def soccer_regressor(input_shape, num_classes=NUM_CLASSES, width=16, blocks=4, dense=128, dropout=0.2,
                     l2=1e-5, bn=True, fusion="late", head="flatten", n_out=4, bn_momentum=0.99, **_):
    """CNN that regresses the box (cx, cy, w, h) in patch-normalised coordinates.

    fusion = 'none'  : class-agnostic (image only)
             'late'  : one-hot class concatenated to the image features (dense head)
             'early' : one-hot class broadcast to constant planes, concatenated to the
                       RGB input channels (the class conditions every convolution)
    head   = 'flatten' keeps spatial layout (needed for localisation), 'gap' discards it.
    """
    img = Input(input_shape, name="image")
    x = L.Rescaling(1 / 255.0)(img)
    inputs = [img]
    if fusion != "none":
        c_in = Input((num_classes,), name="cls")
        inputs.append(c_in)
    if fusion == "early":
        planes = L.Reshape((1, 1, num_classes))(c_in)
        planes = L.UpSampling2D(size=input_shape[:2])(planes)
        x = L.Concatenate(axis=-1)([x, planes])
    x = vgg_backbone(x, width, blocks, 2, l2, bn, bn_momentum)
    x = L.Flatten()(x) if head == "flatten" else L.GlobalAveragePooling2D()(x)
    if fusion == "late":
        x = L.Concatenate()([x, L.Dense(32, activation="relu")(c_in)])
    x = L.Dropout(dropout)(x)
    x = L.Dense(dense, activation="relu", kernel_regularizer=regularizers.l2(l2) if l2 else None)(x)
    if fusion == "late":
        x = L.Concatenate()([x, c_in])
    # n_out = 4 -> (cx, cy, w, h)  [box];  n_out = 2 -> (cx, cy)  [centre only]
    out = L.Dense(n_out, activation="sigmoid", name="box")(x)
    return Model(inputs if len(inputs) > 1 else img, out, name=f"SoccerRegressor-{fusion}")


# --------------------------------------------------------------------------
# losses / metrics for boxes in (cx, cy, w, h) format, normalised to [0, 1]
# --------------------------------------------------------------------------
def _corners(b):
    cx, cy, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def giou_terms(y_true, y_pred):
    tx1, ty1, tx2, ty2 = _corners(y_true)
    px1, py1, px2, py2 = _corners(y_pred)
    iw = tf.nn.relu(tf.minimum(tx2, px2) - tf.maximum(tx1, px1))
    ih = tf.nn.relu(tf.minimum(ty2, py2) - tf.maximum(ty1, py1))
    inter = iw * ih
    union = (tx2 - tx1) * (ty2 - ty1) + (px2 - px1) * (py2 - py1) - inter
    iou = inter / (union + 1e-7)
    cw = tf.maximum(tx2, px2) - tf.minimum(tx1, px1)
    ch = tf.maximum(ty2, py2) - tf.minimum(ty1, py1)
    c_area = cw * ch + 1e-7
    giou = iou - (c_area - union) / c_area
    return iou, giou


def iou_metric(y_true, y_pred):
    return tf.reduce_mean(giou_terms(y_true, y_pred)[0])


iou_metric.__name__ = "iou"


def make_box_loss(name):
    mse = tf.keras.losses.MeanSquaredError()
    huber = tf.keras.losses.Huber(delta=0.05)

    if name == "mse":
        return mse
    if name == "huber":
        return huber
    if name == "giou":   # L1-style anchor + GIoU (as in DETR-like box regression)
        def loss(y_true, y_pred):
            _, giou = giou_terms(y_true, y_pred)
            return tf.reduce_mean(1.0 - giou) + 5.0 * tf.reduce_mean(tf.abs(y_true - y_pred))
        loss.__name__ = "giou_l1"
        return loss
    if name == "mse_giou":
        def loss(y_true, y_pred):
            _, giou = giou_terms(y_true, y_pred)
            return 10.0 * mse(y_true, y_pred) + tf.reduce_mean(1.0 - giou)
        loss.__name__ = "mse_giou"
        return loss
    raise ValueError(name)
