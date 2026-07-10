"""
test_model.py — Evaluate model on the pre-extracted test/ folder.
==================================================================
The test/ folder contains images from the UTKFace test split
(same SEED=42 used in train.py, so they are guaranteed unseen).

Ground truth is parsed directly from the UTKFace filename:
    [age]_[gender]_[race]_[timestamp].jpg.chip.jpg

Usage:
    python test_model.py                 # test all + show 10 sample images
    python test_model.py --show 0        # test all, no display
    python test_model.py --show 20       # test all + show 20 samples
    python test_model.py --save          # also save annotated images
"""

import os, sys, argparse, random
import cv2
import numpy as np
import tensorflow as tf
from model_config import load_age_max, age_group

# ── Config ────────────────────────────────────────────────────────────────────
TEST_DIR   = os.path.join(os.path.dirname(__file__), "test")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "age_gender_model.h5")
IMG_SIZE   = (128, 128)
SEED       = 42

GENDER_LABELS = {0: "Male", 1: "Female"}
MALE_COLOR    = (255, 140, 0)
FEMALE_COLOR  = (147, 20, 255)


# ── Preprocess ────────────────────────────────────────────────────────────────
def preprocess(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, IMG_SIZE).astype(np.float32) / 255.0
    return np.expand_dims(rgb, 0)


# ── Annotate a test image ─────────────────────────────────────────────────────
def annotate(img_bgr, pred_age, pred_gender, true_age, true_gender):
    color     = MALE_COLOR if pred_gender == 0 else FEMALE_COLOR
    grp       = age_group(pred_age)
    pred_str  = f"PRED: {GENDER_LABELS[pred_gender]}, {pred_age}y [{grp}]"
    true_str  = f"TRUE: {GENDER_LABELS[true_gender]}, {true_age}y"

    gender_ok = (pred_gender == true_gender)
    age_err   = abs(pred_age - true_age)
    verdict   = "OK" if gender_ok and age_err <= 5 else "WRONG"
    vcolor    = (0, 200, 0) if verdict == "OK" else (0, 0, 220)

    img = cv2.resize(img_bgr, (256, 256))
    cv2.rectangle(img, (0, 0), (256, 28), color, -1)
    cv2.putText(img, pred_str,  (4, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,255,255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 28), (256, 56), (40,40,40), -1)
    cv2.putText(img, true_str,  (4, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200,200,200), 1, cv2.LINE_AA)
    cv2.putText(img, verdict, (196, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, vcolor, 2, cv2.LINE_AA)
    return img


# ── Main ──────────────────────────────────────────────────────────────────────
def run_test(n_show: int = 10, save: bool = False):
    AGE_MAX = load_age_max()

    if not os.path.exists(MODEL_PATH):
        print("[ERROR] Model not found. Run  python train.py  first.")
        sys.exit(1)
    if not os.path.isdir(TEST_DIR):
        print(f"[ERROR] test/ folder not found: {TEST_DIR}")
        sys.exit(1)

    print("Loading model ...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # ── Collect test images ──────────────────────────────────────────────────
    fnames = sorted([
        f for f in os.listdir(TEST_DIR)
        if f.lower().endswith(".jpg")
    ])
    print(f"Test images found: {len(fnames)}\n")

    gender_correct = 0
    age_errors     = []
    records        = []           # (fname, img, pred_age, pred_g, true_age, true_g)

    print(f"{'Image':<40} {'True':>12}  {'Predicted':>22}  {'Err':>5}  {'G'}")
    print("-" * 90)

    for fname in fnames:
        parts = fname.split("_")
        if len(parts) < 2:
            continue
        try:
            true_age    = int(parts[0])
            true_gender = int(parts[1])
        except ValueError:
            continue
        if true_gender not in (0, 1):
            continue

        img = cv2.imread(os.path.join(TEST_DIR, fname))
        if img is None:
            continue

        inp = preprocess(img)
        age_raw, gen_raw = model.predict(inp, verbose=0)

        pred_age    = int(round(float(age_raw[0][0])  * AGE_MAX))
        pred_gender = int(round(float(gen_raw[0][0])))

        age_err      = abs(pred_age - true_age)
        gender_match = (pred_gender == true_gender)

        age_errors.append(age_err)
        if gender_match:
            gender_correct += 1

        g_mark = "✓" if gender_match else "✗"
        print(f"  {fname:<38} "
              f"{GENDER_LABELS[true_gender]:>6}/{true_age:>3}y  "
              f"{GENDER_LABELS[pred_gender]:>6}/{pred_age:>3}y "
              f"[{age_group(pred_age):<12}]  "
              f"{age_err:>3}y  {g_mark}")

        records.append((fname, img.copy(), pred_age, pred_gender, true_age, true_gender))

    # ── Summary ──────────────────────────────────────────────────────────────
    n = len(age_errors)
    if n == 0:
        print("No valid images found in test/ folder.")
        return

    print("\n" + "=" * 60)
    print("  TEST SET RESULTS")
    print("=" * 60)
    print(f"  Images tested       : {n}")
    print(f"  Gender accuracy     : {gender_correct}/{n}  ({gender_correct/n*100:.1f}%)")
    print(f"  Age MAE             : {sum(age_errors)/n:.1f} yrs")
    print(f"  Age within ±3 yrs   : {sum(1 for e in age_errors if e<=3)/n*100:.1f}%")
    print(f"  Age within ±5 yrs   : {sum(1 for e in age_errors if e<=5)/n*100:.1f}%")
    print(f"  Age within ±10 yrs  : {sum(1 for e in age_errors if e<=10)/n*100:.1f}%")
    print("=" * 60)

    # ── Show / save annotated samples ────────────────────────────────────────
    if n_show <= 0:
        return

    random.seed(SEED)
    samples = random.sample(records, min(n_show, len(records)))

    if save:
        out_dir = os.path.join(os.path.dirname(__file__), "test_results")
        os.makedirs(out_dir, exist_ok=True)

    cols   = min(len(samples), 5)
    rows   = (len(samples) + cols - 1) // cols
    canvas = np.zeros((rows * 270, cols * 260, 3), dtype=np.uint8)

    for idx, (fname, img, pa, pg, ta, tg) in enumerate(samples):
        ann = annotate(img, pa, pg, ta, tg)
        r, c = divmod(idx, cols)
        canvas[r*270: r*270+256, c*260: c*260+256] = ann

        if save:
            cv2.imwrite(os.path.join(out_dir, f"test_{idx:03d}_{fname}"), ann)

    cv2.imshow(f"Test Results — {len(samples)} samples  [any key to close]", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if save:
        print(f"\n  Annotated samples saved -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate model on test/ folder")
    parser.add_argument("--show", type=int, default=10,
                        help="Number of sample images to display (default: 10, 0=none)")
    parser.add_argument("--save", action="store_true",
                        help="Save annotated sample images to test_results/")
    args = parser.parse_args()
    run_test(n_show=args.show, save=args.save)
