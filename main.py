"""
main.py — Gender & Age Detection — Entry Point
================================================
Run this file to start the project.
It will ask you to choose between:
  1. Real-time Webcam Detection
  2. Single Image Detection
  3. Train the Model
"""

import os
import sys

# ─── ASCII Banner ────────────────────────────────────────────────────────────
BANNER = r"""
  ____                _            _                    _       _            
 / ___| ___ _ __   __| | ___ _ __| |    __ _  __ _  __| |  ___| |_ _ __ ___
| |  _ / _ \ '_ \ / _` |/ _ \ '__| |   / _` |/ _` |/ _` | / _ \ __| '__/ __|
| |_| |  __/ | | | (_| |  __/ |  | |__| (_| | (_| | (_| ||  __/ |_| |  \__ \
 \____|\___|_| |_|\__,_|\___|_|  |_____\__,_|\__, |\__,_| \___|\__|_|  |___/
                                              |___/                          
         Gender & Age Detection System  |  UTKFace Dataset
"""

# ─── Colors for terminal ─────────────────────────────────────────────────────
class C:
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    CYAN   = "\033[96m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    BLUE   = "\033[94m"
    PURPLE = "\033[95m"

def color(text, col):
    """Wrap text in ANSI color (works on Windows 10+ terminals)."""
    try:
        # Enable ANSI on Windows
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:
        pass
    return f"{col}{text}{C.RESET}"


def print_banner():
    print(color(BANNER, C.CYAN))
    print(color("=" * 70, C.BLUE))


def print_menu():
    print()
    print(color("  Choose a mode:", C.BOLD))
    print()
    print(color("  [1]", C.GREEN)  + "  Real-time Webcam Detection")
    print(color("  [2]", C.YELLOW) + "  Single Image Detection")
    print(color("  [3]", C.PURPLE) + "  Train the Model")
    print(color("  [4]", C.CYAN)   + "  Test Model on UTKFace Test Set")
    print(color("  [0]", C.RED)    + "  Exit")
    print()
    print(color("=" * 70, C.BLUE))


def check_model():
    model_path = os.path.join(os.path.dirname(__file__), "age_gender_model.h5")
    if not os.path.exists(model_path):
        print(color("\n  [!] Model not found! Please train first (option 3).\n", C.RED))
        return False
    return True


def run_webcam():
    if not check_model():
        return
    print(color("\n  Starting webcam ... Press  q  to quit,  s  to save snapshot.\n", C.CYAN))
    from detect import main as detect_main
    detect_main()


def run_image():
    if not check_model():
        return
    print()
    image_path = input(color("  Enter image path: ", C.YELLOW)).strip().strip('"').strip("'")

    if not image_path:
        print(color("  [!] No path entered.", C.RED))
        return

    if not os.path.exists(image_path):
        print(color(f"  [!] File not found: {image_path}", C.RED))
        return

    show = input(color("  Show result window? [Y/n]: ", C.YELLOW)).strip().lower()
    display = show not in ("n", "no")

    print(color("\n  Running prediction ...\n", C.CYAN))
    from predict_image import predict_on_image
    results = predict_on_image(image_path, display=display)

    print()
    print(color("  Results:", C.GREEN))
    for i, r in enumerate(results, 1):
        print(color(f"    Face {i}: ", C.BOLD) +
              f"Gender = {r['gender']}  |  "
              f"Age = {r['age']} yrs  |  "
              f"Confidence = {r['confidence']*100:.0f}%")
    print()


def run_training():
    print(color("\n  Starting model training ...\n", C.PURPLE))
    from train import main as train_main
    train_main()


def run_testing():
    if not check_model():
        return
    show_input = input(color("  How many sample images to display? [10]: ", C.YELLOW)).strip()
    try:
        n_show = int(show_input) if show_input else 10
    except ValueError:
        n_show = 10
    save = input(color("  Save annotated samples to test_results/? [y/N]: ", C.YELLOW)).strip().lower() in ("y", "yes")
    print(color("\n  Running test evaluation on test/ folder ...\n", C.CYAN))
    from test_model import run_test
    run_test(n_show=n_show, save=save)


def main():
    os.system("cls" if os.name == "nt" else "clear")
    print_banner()

    while True:
        print_menu()
        try:
            choice = input(color("  Enter your choice [0-4]: ", C.CYAN)).strip()
        except (KeyboardInterrupt, EOFError):
            print(color("\n\n  Goodbye!\n", C.GREEN))
            sys.exit(0)

        if choice == "1":
            run_webcam()
        elif choice == "2":
            run_image()
        elif choice == "3":
            run_training()
        elif choice == "4":
            run_testing()
        elif choice == "0":
            print(color("\n  Goodbye!\n", C.GREEN))
            sys.exit(0)
        else:
            print(color("  [!] Invalid choice. Please enter 0–4.", C.RED))

        # Pause before re-showing menu
        input(color("\n  Press Enter to return to menu ...", C.BLUE))
        os.system("cls" if os.name == "nt" else "clear")
        print_banner()


if __name__ == "__main__":
    main()
