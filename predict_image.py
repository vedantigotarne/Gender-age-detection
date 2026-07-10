"""
predict_image.py — Run gender & age detection on a single image file.

Usage:
    python predict_image.py path/to/image.jpg
    python predict_image.py path/to/image.jpg --no-display
"""

import os
import sys
import argparse
import cv2
import numpy as np
import tensorflow as tf
from model_config import load_age_max, age_group

MODEL_PATH    = os.path.join(os.path.dirname(__file__), "age_gender_model.h5")
CASCADE_PATH  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
IMG_SIZE      = (128, 128)     # must match train.py
GENDER_LABELS = {0: "Male", 1: "Female"}
MALE_COLOR    = (255, 140, 0)
FEMALE_COLOR  = (147, 20, 255)


def predict_on_image(image_path: str, display: bool = True):
    AGE_MAX = load_age_max()    # read from age_max.txt saved at training time
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        print("  → Run  python train.py  first.")
        sys.exit(1)

    model    = tf.keras.models.load_model(MODEL_PATH, compile=False)
    detector = cv2.CascadeClassifier(CASCADE_PATH)

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        sys.exit(1)

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Try Haar cascade with relaxed params first
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20)
    )

    # Fallback: if no face found (e.g. pre-cropped UTKFace images),
    # treat the entire image as one face ROI
    if len(faces) == 0:
        print(f"No face detected by cascade — using full image as face ROI (fallback mode)")
        h_img, w_img = frame.shape[:2]
        faces = [(0, 0, w_img, h_img)]
        fallback = True
    else:
        print(f"Found {len(faces)} face(s) in {os.path.basename(image_path)}")
        fallback = False

    results = []
    for i, (x, y, w, h) in enumerate(faces):
        if not fallback:
            pad = int(0.10 * max(w, h))
            x1  = max(0, x - pad)
            y1  = max(0, y - pad)
            x2  = min(frame.shape[1], x + w + pad)
            y2  = min(frame.shape[0], y + h + pad)
        else:
            x1, y1, x2, y2 = x, y, x + w, y + h

        face_roi = frame[y1:y2, x1:x2]
        face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        face_rgb = cv2.resize(face_rgb, IMG_SIZE).astype(np.float32) / 255.0
        inp      = np.expand_dims(face_rgb, 0)

        age_pred, gender_pred = model.predict(inp, verbose=0)
        age        = int(round(float(age_pred[0][0]) * AGE_MAX))  # [0,1] -> years
        gender     = int(round(float(gender_pred[0][0])))
        confidence = float(gender_pred[0][0]) if gender == 1 else 1 - float(gender_pred[0][0])
        gender_str = GENDER_LABELS.get(gender, "Unknown")
        color      = MALE_COLOR if gender == 0 else FEMALE_COLOR
        grp        = age_group(age)
        label      = f"{gender_str} ({confidence*100:.0f}%), {age} yrs [{grp}]"

        print(f"  Face {i+1}: {label}")
        results.append({"age": age, "gender": gender_str, "confidence": confidence})

        # Draw bounding box + label
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        banner_y = max(y1 - 32, 0)
        cv2.rectangle(frame, (x1, banner_y), (x2, banner_y + 32), color, -1)
        cv2.putText(
            frame, label,
            (x1 + 4, banner_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
        )

    if display:
        cv2.imshow("Prediction Result  [press any key to close]", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # Save annotated output next to the input file
    out_path = os.path.splitext(image_path)[0] + "_predicted.jpg"
    cv2.imwrite(out_path, frame)
    print(f"Saved annotated image -> {out_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--no-display", action="store_true",
                        help="Skip displaying the image window")
    args = parser.parse_args()
    predict_on_image(args.image, display=not args.no_display)
