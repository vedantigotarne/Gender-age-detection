"""
test_folder.py — Run the trained model on every image inside  test_images/
==========================================================================
Usage:
    python test_folder.py                # evaluate all images, print results
    python test_folder.py --show         # also display annotated images
    python test_folder.py --show --save  # save annotated images to test_results/
"""

import os, sys, argparse
import cv2
import numpy as np
import tensorflow as tf
from model_config import load_age_max, age_group

# ── Config ────────────────────────────────────────────────────────────────────
TEST_DIR   = os.path.join(os.path.dirname(__file__), "test_images")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "age_gender_model.h5")
IMG_SIZE   = (128, 128)

GENDER_LABELS = {0: "Male", 1: "Female"}
MALE_COLOR    = (255, 140, 0)
FEMALE_COLOR  = (147, 20, 255)


# ── Helpers ───────────────────────────────────────────────────────────────────
def preprocess(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, IMG_SIZE).astype(np.float32) / 255.0
    return np.expand_dims(rgb, 0)


def annotate(img_bgr, pred_age, pred_gender, true_age, true_gender):
    color    = MALE_COLOR if pred_gender == 0 else FEMALE_COLOR
    grp      = age_group(pred_age)
    pred_str = f"PRED: {GENDER_LABELS[pred_gender]}, {pred_age}y [{grp}]"
    true_str = f"TRUE: {GENDER_LABELS[true_gender]}, {true_age}y"

    gender_ok = (pred_gender == true_gender)
    age_err   = abs(pred_age - true_age)
    verdict   = "OK" if gender_ok and age_err <= 5 else "WRONG"
    vcolor    = (0, 200, 0) if verdict == "OK" else (0, 0, 220)

    img_bgr = cv2.resize(img_bgr, (256, 256))
    cv2.rectangle(img_bgr, (0, 0), (256, 30), color, -1)
    cv2.putText(img_bgr, pred_str, (4, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(img_bgr, (0, 30), (256, 58), (40, 40, 40), -1)
    cv2.putText(img_bgr, true_str, (4, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(img_bgr, verdict, (196, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, vcolor, 2, cv2.LINE_AA)
    return img_bgr


# ── Main ──────────────────────────────────────────────────────────────────────
def run(show: bool = False, save: bool = False):
    AGE_MAX = load_age_max()

    if not os.path.exists(MODEL_PATH):
        print("[ERROR] Model not found. Run  python train.py  first.")
        sys.exit(1)

    if not os.path.isdir(TEST_DIR):
        print(f"[ERROR] test_images/ folder not found at: {TEST_DIR}")
        sys.exit(1)

    print("Loading model ...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # Collect valid UTKFace images from test_images/
    image_files = sorted([
        f for f in os.listdir(TEST_DIR) if f.lower().endswith(".jpg")
    ])

    if not image_files:
        print("[ERROR] No .jpg images found in test_images/")
        sys.exit(1)

    print(f"\nRunning predictions on {len(image_files)} images in  test_images/\n")
    print(f"  {'Image':<40}  {'True':>12}  {'Predicted':>20}  {'Err':>5}  Gender")
    print("  " + "-" * 85)

    gender_correct = 0
    age_errors     = []
    annotated      = []

    for fname in image_files:
        path = os.path.join(TEST_DIR, fname)
        img  = cv2.imread(path)
        if img is None:
            print(f"  [SKIP] Cannot read: {fname}")
            continue

        # Parse ground truth from filename (UTKFace format: age_gender_race_*.jpg)
        parts = fname.split("_")
        try:
            true_age    = int(parts[0])
            true_gender = int(parts[1])
        except (ValueError, IndexError):
            print(f"  [SKIP] Bad filename format: {fname}")
            continue

        if true_gender not in (0, 1) or not (0 <= true_age <= 116):
            print(f"  [SKIP] Invalid labels in filename: {fname}")
            continue

        # Predict
        inp                      = preprocess(img)
        age_pred_raw, gen_pred_raw = model.predict(inp, verbose=0)
        pred_age    = int(round(float(age_pred_raw[0][0]) * AGE_MAX))
        pred_gender = int(round(float(gen_pred_raw[0][0])))

        age_err      = abs(pred_age - true_age)
        gender_match = (pred_gender == true_gender)

        age_errors.append(age_err)
        if gender_match:
            gender_correct += 1

        mark = " OK" if gender_match and age_err <= 5 else " XX"
        print(f"  {fname:<40}  "
              f"{GENDER_LABELS[true_gender]:>6}/{true_age:>3}y  "
              f"{GENDER_LABELS[pred_gender]:>6}/{pred_age:>3}y [{age_group(pred_age):<12}]  "
              f"{age_err:>4}y  {mark}")

        if show or save:
            ann = annotate(img.copy(), pred_age, pred_gender, true_age, true_gender)
            annotated.append((fname, ann))

    # ── Summary ───────────────────────────────────────────────────────────────
    n = len(age_errors)
    if n == 0:
        print("\n[WARNING] No valid images were processed.")
        return

    print("\n" + "=" * 55)
    print("  FOLDER TEST SUMMARY")
    print("=" * 55)
    print(f"  Images tested      : {n}")
    print(f"  Gender accuracy    : {gender_correct / n * 100:.1f}%  ({gender_correct}/{n})")
    print(f"  Age MAE            : {sum(age_errors) / n:.1f} yrs")
    print(f"  Age within ±3 yrs  : {sum(1 for e in age_errors if e <= 3) / n * 100:.1f}%")
    print(f"  Age within ±5 yrs  : {sum(1 for e in age_errors if e <= 5) / n * 100:.1f}%")
    print("=" * 55)

    # ── Display / save annotated grid ─────────────────────────────────────────
    if annotated:
        cols   = min(len(annotated), 5)
        rows   = (len(annotated) + cols - 1) // cols
        canvas = np.zeros((rows * 270, cols * 260, 3), dtype=np.uint8)

        for idx, (fname, img_ann) in enumerate(annotated):
            r, c = divmod(idx, cols)
            canvas[r * 270: r * 270 + 256, c * 260: c * 260 + 256] = img_ann

        if save:
            out_dir = os.path.join(os.path.dirname(__file__), "test_results")
            os.makedirs(out_dir, exist_ok=True)
            for idx, (fname, img_ann) in enumerate(annotated):
                cv2.imwrite(os.path.join(out_dir, f"folder_{idx:03d}_{fname}"), img_ann)
            print(f"\n  Annotated images saved -> {out_dir}")

        if show:
            cv2.imshow("test_images results  [press any key]", canvas)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true",
                        help="Display annotated result grid")
    parser.add_argument("--save", action="store_true",
                        help="Save annotated images to test_results/")
    args = parser.parse_args()
    run(show=args.show, save=args.save)
