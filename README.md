# Cattle Breed Prediction

A Flask + TensorFlow/Keras web app (and CLI script) that predicts bovine/cattle breed from an image.

## Features

- Upload an image from your computer **or** paste an image URL
- Returns predicted breed name + confidence score
- Includes a small CLI tester script for quick terminal predictions

## Tech Stack

- Python 3.11+
- Flask
- TensorFlow / Keras
- NumPy, Pillow

## Project Structure

- `app.py` — Flask web app
- `predict_terminal.py` — CLI test script (downloads an image URL and predicts)
- `bovine_breed_classifier.keras` — trained Keras model
- `templates/index.html` — UI
- `static/` — uploaded/downloaded images
- `requirements.txt` — Python dependencies

## Setup (Windows)

1. Create and activate a virtual environment (recommended):

   - PowerShell:
     - `python -m venv venv`
     - `venv\Scripts\Activate.ps1`

   - CMD:
     - `python -m venv venv`
     - `venv\Scripts\activate.bat`

2. Install dependencies:

   - `pip install -r requirements.txt`

## Run the Web App

- `python app.py`
- Open: `http://127.0.0.1:5000/`

Use either:
- **Choose file** (upload), or
- Paste an **image URL**

## Run the CLI Predictor

- `python predict_terminal.py`

This script downloads `IMAGE_URL_TO_TEST` (configured in the file), preprocesses it to `224x224`, and prints prediction + confidence.

## Model Output Classes

The web app and CLI use the same `CLASS_NAMES` list (41 classes) in the exact order the model was trained on.

If predictions look wrong, the most common cause is a mismatch between:
- the model output size (number of logits/probabilities), and
- the length/order of `CLASS_NAMES`

## Troubleshooting

- **Error: `name 'np' is not defined`**
  - Fix: ensure NumPy is imported as `import numpy as np` in `app.py`.

- **URL image won’t load**
  - Some image hosts block direct downloads. Try a different direct image URL (ending in `.jpg`, `.png`, etc.)

- **Pillow cannot identify image file**
  - The URL may not be a raw image (could be HTML). Use a direct image link.

## Notes

- Uploaded/downloaded images are saved into `static/`.
- The app runs with `debug=True` in `app.py`. For production, set `debug=False` and use a production WSGI server.
