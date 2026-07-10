"""
Real-Time Gender & Age Detection with OpenCV
=============================================
Uses the trained model (age_gender_model.h5) and live webcam feed
with Haar Cascade face detection.

Controls:
  q  →  quit
  s  →  save snapshot
"""

import os
import sys
import cv2
import numpy as np
import tensorflow as tf
from datetime import datetime
from model_config import load_age_max, age_group

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH    = os.path.join(os.path.dirname(__file__), "age_gender_model.h5")
CASCADE_PATH  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
IMG_SIZE      = (128, 128)     # must match train.py
GENDER_LABELS = {0: "Male", 1: "Female"}

# Colour palette
MALE_COLOR   = (255, 140, 0)      # Deep sky blue (BGR)
FEMALE_COLOR = (147, 20, 255)     # Deep pink (BGR)
BOX_ALPHA    = 0.35


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at: {MODEL_PATH}")
        print("  → Please run  python train.py  first to train the model.")
        sys.exit(1)
    print(f"Loading model from {MODEL_PATH} …")
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def preprocess_face(face_roi):
    """BGR crop → normalised RGB tensor."""
    face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, IMG_SIZE)
    face = face.astype(np.float32) / 255.0
    return np.expand_dims(face, axis=0)


def draw_overlay(frame, x, y, w, h, label_text, color):
    """Draw semi-transparent rectangle + label banner."""
    overlay = frame.copy()
    # Face box
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, BOX_ALPHA, frame, 1 - BOX_ALPHA, 0, frame)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Label background
    label_h = 28
    cv2.rectangle(frame, (x, y - label_h - 4), (x + w, y), color, -1)

    # Label text
    cv2.putText(
        frame, label_text,
        (x + 4, y - 6),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
    )


def main():
    AGE_MAX  = load_age_max()    # read from age_max.txt saved at training time
    model    = load_model()
    detector = cv2.CascadeClassifier(CASCADE_PATH)

    if not os.path.exists(CASCADE_PATH):
        print(f"[ERROR] Haar cascade not found: {CASCADE_PATH}")
        sys.exit(1)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        sys.exit(1)

    print("\nWebcam started.  Press  q  to quit,  s  to save snapshot.\n")

    snapshot_dir = os.path.join(os.path.dirname(__file__), "snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)

    fps_counter, fps_start = 0, cv2.getTickCount()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        for (x, y, w, h) in faces:
            # Add padding around face
            pad = int(0.10 * max(w, h))
            x1  = max(0, x - pad)
            y1  = max(0, y - pad)
            x2  = min(frame.shape[1], x + w + pad)
            y2  = min(frame.shape[0], y + h + pad)

            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            inp = preprocess_face(face_roi)
            age_pred, gender_pred = model.predict(inp, verbose=0)

            age        = int(round(float(age_pred[0][0]) * AGE_MAX))  # [0,1] -> years
            gender     = int(round(float(gender_pred[0][0])))
            gender_str = GENDER_LABELS.get(gender, "Unknown")
            color      = MALE_COLOR if gender == 0 else FEMALE_COLOR
            grp        = age_group(age)
            label      = f"{gender_str}, {age} yrs ({grp})"
            draw_overlay(frame, x1, y1, x2 - x1, y2 - y1, label, color)

        # FPS counter
        fps_counter += 1
        elapsed = (cv2.getTickCount() - fps_start) / cv2.getTickFrequency()
        if elapsed >= 1.0:
            fps = fps_counter / elapsed
            fps_counter, fps_start = 0, cv2.getTickCount()
        else:
            fps = fps_counter / max(elapsed, 1e-6)

        cv2.putText(
            frame, f"FPS: {fps:.1f}",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"Faces: {len(faces)}",
            (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2, cv2.LINE_AA
        )

        cv2.imshow("Gender & Age Detection  [q=quit  s=snapshot]", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(snapshot_dir, f"snapshot_{ts}.jpg")
            cv2.imwrite(path, frame)
            print(f"Snapshot saved → {path}")

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
