# Gender & Age Detection System

A deep learning project that predicts gender and estimates age from face images. It uses a Convolutional Neural Network (CNN) trained on the [UTKFace Dataset](https://susanqq.github.io/UTKFace/) and features real-time webcam detection using Haar Cascades.

## Features

- **Real-time Webcam Detection**: Detects faces live via webcam and predicts gender and age instantly.
- **Single Image Detection**: Pass an image path to predict gender and age for all faces in the image.
- **Custom Model Training**: Train the model yourself on the UTKFace dataset.
- **Model Evaluation**: Test the trained model against a designated test set.
- **Interactive Menu**: A user-friendly command-line interface (CLI) to easily navigate the project's features.

## Prerequisites

- **Python 3.7+**
- A working webcam (for real-time detection)

## Installation

1. Clone or download the repository to your local machine.
2. Navigate to the project directory:
   ```bash
   cd Gender-age-detection
   ```
3. (Optional but recommended) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   
   # Windows:
   .venv\Scripts\activate
   # Linux/Mac:
   source .venv/bin/activate
   ```
4. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   > **Note:** This project relies on `opencv-python<5` due to its dependency on Haar Cascades for face detection.

## Usage

The project is designed to be run from a single entry point: `main.py`.

```bash
python main.py
```

Upon running, you'll be greeted with an interactive menu:

```text
  Choose a mode:

  [1]  Real-time Webcam Detection
  [2]  Single Image Detection
  [3]  Train the Model
  [4]  Test Model on UTKFace Test Set
  [0]  Exit
```

### Modes

1. **Real-time Webcam Detection**: Opens your default webcam. It will draw bounding boxes around detected faces and overlay the predicted gender and age.
   - Press `s` to save a snapshot to the `snapshots/` folder.
   - Press `q` to quit the webcam feed.
2. **Single Image Detection**: Prompts you for the path to an image file. It will output the predictions and optionally display the image with overlays.
3. **Train the Model**: Starts the training process using the UTKFace dataset. The resulting weights will be saved as `age_gender_model.h5`.
4. **Test Model**: Evaluates the trained model's accuracy on the test set and prints a classification report.

## Project Structure

- `main.py` - The interactive CLI entry point.
- `train.py` - Script to parse the UTKFace dataset and train the CNN.
- `detect.py` - Handles real-time face detection and prediction via webcam.
- `predict_image.py` - Handles prediction on single static images.
- `test_model.py` - Evaluates the model's accuracy and performance.
- `test_folder.py` - Utility to test the model across an entire folder of images.
- `model_config.py` - Defines the model architecture and configuration.
- `age_gender_model.h5` - The saved weights of the trained model.
- `requirements.txt` - Python dependencies.

## Acknowledgements

- The [UTKFace Dataset](https://susanqq.github.io/UTKFace/) for providing a large-scale face dataset with age and gender annotations.
- The OpenCV library for robust real-time computer vision utilities.
- TensorFlow & Keras for the deep learning backend.
