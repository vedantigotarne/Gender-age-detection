"""
Shared config loader for all inference scripts.
Reads AGE_MAX from age_max.txt saved during training.
"""
import os

_BASE = os.path.dirname(__file__)
MODEL_PATH   = os.path.join(_BASE, "age_gender_model.h5")
CASCADE_PATH = None   # set per-script after import cv2
IMG_SIZE     = (128, 128)
AGE_MAX_PATH = os.path.join(_BASE, "age_max.txt")


def load_age_max() -> float:
    """Read AGE_MAX from the file saved by train.py."""
    if os.path.exists(AGE_MAX_PATH):
        try:
            v = float(open(AGE_MAX_PATH).read().strip())
            print(f"[config] AGE_MAX = {v:.1f}  (loaded from age_max.txt)")
            return v
        except Exception:
            pass
    print("[config] age_max.txt not found — using default AGE_MAX = 116.0")
    return 116.0


def age_group(age: int) -> str:
    """Return a human-readable age group label."""
    if age <= 12:
        return "Child"
    elif age <= 17:
        return "Teen"
    elif age <= 25:
        return "Young Adult"
    elif age <= 35:
        return "Adult"
    elif age <= 50:
        return "Middle-aged"
    else:
        return "Senior"
