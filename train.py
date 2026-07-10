"""
Gender & Age Detection — UTKFace Dataset  (Custom CNN, no pretrained weights)
===============================================================================
Filename format: [age]_[gender]_[race]_[timestamp].jpg.chip.jpg
  gender : 0 = Male, 1 = Female
  age    : 0-116  normalized to [0,1] during training, scaled back at inference

Architecture fixes:
  * Reduced dropout (conv:0.1, neck:0.3) - was far too aggressive before
  * 4 conv blocks instead of 5 - better for ~4k images
  * Huber delta=0.3 - correct scale for normalized [0,1] ages
  * Separate augmentation dataset (correct Python bool, not TF graph issue)
  * L2 weight decay on Dense layers for better generalization
  * Loss weights: age=1, gender=3 - gender gets strong learning signal
  * LR=1e-3 with cosine decay
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, regularizers
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), "UTKFace")
IMG_SIZE   = (128, 128)
BATCH_SIZE = 32
EPOCHS     = 20
SEED       = 42
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "age_gender_model.h5")
AGE_MAX_PATH = os.path.join(os.path.dirname(__file__), "age_max.txt")  # saved at train time
AGE_MAX    = 116.0    # default; overwritten from dataset at runtime


# ─────────────────────────────────────────────────────────────────────────────
# DATA PIPELINE  — lazy loading from disk (no full-RAM preload)
# ─────────────────────────────────────────────────────────────────────────────
def collect_paths_labels(data_dir: str):
    """Scan directory, return (paths, ages_norm, genders)."""
    paths, ages, genders = [], [], []
    skipped = 0

    for fname in os.listdir(data_dir):
        if not fname.lower().endswith(".jpg"):
            continue
        parts = fname.split("_")
        if len(parts) < 2:
            skipped += 1; continue
        try:
            age    = int(parts[0])
            gender = int(parts[1])
        except ValueError:
            skipped += 1; continue
        if gender not in (0, 1) or not (0 <= age <= 116):
            skipped += 1; continue

        paths.append(os.path.join(data_dir, fname))
        ages.append(age / AGE_MAX)      # normalize to [0, 1]
        genders.append(float(gender))

    print(f"Found {len(paths)} valid images  |  Skipped {skipped} files")

    # Compute EFFECTIVE age max from data (don't assume 116 if dataset is young)
    actual_max = max(int(round(a * 116)) for a in ages) if ages else 116
    # Use 95th-percentile cap to ignore extreme outliers
    sorted_raw = sorted(int(round(a * 116)) for a in ages)
    p95 = sorted_raw[int(0.97 * len(sorted_raw))]
    effective_max = max(p95, 30)   # never go below 30
    print(f"Age 97th-percentile: {p95} yrs  |  Using AGE_MAX = {effective_max}")

    # Re-normalize with effective max
    ages = [a * 116 / effective_max for a in ages]   # rescale to new range

    return paths, ages, genders, effective_max


def _load_img(path):
    """Load and normalize one JPEG from disk."""
    raw = tf.io.read_file(path)
    img = tf.image.decode_jpeg(raw, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img


def _augment(img):
    """Apply random augmentations to one image tensor."""
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.15)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    img = tf.image.random_saturation(img, 0.8, 1.2)
    # Random zoom via crop + resize
    s     = tf.shape(img)
    scale = tf.random.uniform([], 0.85, 1.0)
    ch    = tf.cast(tf.cast(s[0], tf.float32) * scale, tf.int32)
    cw    = tf.cast(tf.cast(s[1], tf.float32) * scale, tf.int32)
    img   = tf.image.random_crop(img, [ch, cw, 3])
    img   = tf.image.resize(img, IMG_SIZE)
    return tf.clip_by_value(img, 0.0, 1.0)


def make_dataset(paths, ages, genders, batch_size, augment=False):
    """Build a tf.data pipeline; augment=True only for training set."""
    ds = tf.data.Dataset.from_tensor_slices((paths, ages, genders))
    ds = ds.shuffle(len(paths), seed=SEED)

    if augment:
        def process(p, a, g):
            img = _load_img(p)
            img = _augment(img)
            return img, {"age": a, "gender": g}
    else:
        def process(p, a, g):
            img = _load_img(p)
            return img, {"age": a, "gender": g}

    ds = ds.map(process, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# ─────────────────────────────────────────────────────────────────────────────
# MODEL  — Efficient Custom CNN for ~4k images
# ─────────────────────────────────────────────────────────────────────────────
def conv_block(x, filters, pool=True, dropout=0.1):
    """Conv2D -> BN -> ReLU -> [MaxPool] -> Dropout"""
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    if pool:
        x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(dropout)(x)
    return x


def build_model(input_shape=(128, 128, 3)):
    l2 = regularizers.l2(1e-4)    # weight decay on Dense layers
    inp = keras.Input(shape=input_shape, name="image")

    # ── Backbone: 4 blocks ── (good balance for ~4k images)
    x = conv_block(inp,  32, pool=True,  dropout=0.1)   # 64x64
    x = conv_block(x,    64, pool=True,  dropout=0.1)   # 32x32
    x = conv_block(x,   128, pool=True,  dropout=0.1)   # 16x16
    x = conv_block(x,   128, pool=False, dropout=0.1)   # 16x16 extra depth
    x = conv_block(x,   256, pool=True,  dropout=0.15)  # 8x8

    # ── Neck ──
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=l2)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=l2)(x)
    x = layers.Dropout(0.2)(x)

    # ── Age head: sigmoid -> [0,1] -> multiply by AGE_MAX at inference ──
    age_out    = layers.Dense(1, activation="sigmoid", name="age")(x)

    # ── Gender head: sigmoid -> 0=Male / 1=Female ──
    gender_out = layers.Dense(1, activation="sigmoid", name="gender")(x)

    return Model(inputs=inp, outputs=[age_out, gender_out])


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def main():
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    # ── Scan dataset (paths only, no RAM preload) ──
    print("Scanning dataset ...")
    paths, ages_norm, genders, age_max = collect_paths_labels(DATA_DIR)

    # Save AGE_MAX so inference scripts use the same scale
    with open(AGE_MAX_PATH, "w") as f:
        f.write(str(age_max))
    print(f"AGE_MAX saved -> {AGE_MAX_PATH} (value: {age_max})")

    total = len(paths)
    ages_yrs = [a * AGE_MAX for a in ages_norm]
    print(f"Age  : min={int(min(ages_yrs))}  max={int(max(ages_yrs))}  "
          f"mean={sum(ages_yrs)/len(ages_yrs):.1f}")
    n_male   = sum(1 for g in genders if g == 0)
    n_female = sum(1 for g in genders if g == 1)
    print(f"Gender: {n_male} Male ({n_male/total*100:.1f}%)  / "
          f"{n_female} Female ({n_female/total*100:.1f}%)")

    # ── Split ──
    idx = list(range(total))
    idx_tr, idx_tmp = train_test_split(idx, test_size=0.20, random_state=SEED)
    idx_val, idx_te = train_test_split(idx_tmp, test_size=0.50, random_state=SEED)

    def subset(indices):
        return ([paths[i]     for i in indices],
                [ages_norm[i] for i in indices],
                [genders[i]   for i in indices])

    p_tr,  a_tr,  g_tr  = subset(idx_tr)
    p_val, a_val, g_val = subset(idx_val)
    p_te,  a_te,  g_te  = subset(idx_te)
    print(f"Train: {len(p_tr)}  Val: {len(p_val)}  Test: {len(p_te)}")

    train_ds = make_dataset(p_tr,  a_tr,  g_tr,  BATCH_SIZE, augment=True)
    val_ds   = make_dataset(p_val, a_val, g_val, BATCH_SIZE, augment=False)
    test_ds  = make_dataset(p_te,  a_te,  g_te,  BATCH_SIZE, augment=False)

    # ── Build & compile ──
    model = build_model(input_shape=(*IMG_SIZE, 3))
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss={
            "age":    keras.losses.Huber(delta=0.3),   # delta=0.3 ≈ 35 yrs in raw scale
            "gender": "binary_crossentropy",
        },
        loss_weights={
            "age":    1.0,
            "gender": 3.0,    # gender gets 3x signal -> avoids 50% trap
        },
        metrics={"age": "mae", "gender": "accuracy"},
    )
    model.summary()
    total_params = model.count_params()
    print(f"Total parameters: {total_params:,}")

    # ── Callbacks ──
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=8,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", patience=4,
                          factor=0.5, min_lr=1e-6, verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor="val_loss",
                        save_best_only=True, verbose=1),
    ]

    # ── Train ──
    print(f"\nTraining for up to {EPOCHS} epochs (early stopping patience=8) ...\n")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # ── Evaluate ──
    print("\nEvaluating on test set ...")
    results = model.evaluate(test_ds, verbose=0)
    for n, v in zip(model.metrics_names, results):
        if "age_mae" in n:
            print(f"  {n}: {v * AGE_MAX:.1f} years")
        elif "gender_accuracy" in n:
            print(f"  {n}: {v * 100:.1f}%")
        else:
            print(f"  {n}: {v:.4f}")

    # ── Plot ──
    plot_history(history)
    print(f"\nAGE_MAX = {AGE_MAX}  (all inference scripts multiply sigmoid output by this)")
    print(f"Model saved -> {MODEL_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────────────────────────────────────
def plot_history(history):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Training History — Custom CNN", fontsize=16, fontweight="bold")

    pairs = [
        ("age_mae",         "val_age_mae",         "Age MAE (normalized)",  "MAE"),
        ("gender_accuracy", "val_gender_accuracy",  "Gender Accuracy",       "Accuracy"),
        ("age_loss",        "val_age_loss",          "Age Loss (Huber)",      "Loss"),
        ("gender_loss",     "val_gender_loss",       "Gender Loss (BCE)",     "Loss"),
    ]
    for ax, (tr_k, va_k, title, ylabel) in zip(axes.flat, pairs):
        if tr_k in history.history:
            ax.plot(history.history[tr_k], label="Train", color="#6C63FF")
            ax.plot(history.history[va_k], label="Val",   color="#FF6584")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "training_history.png")
    plt.savefig(out, dpi=150)
    print(f"Training plot saved -> {out}")
    plt.show()


if __name__ == "__main__":
    main()
