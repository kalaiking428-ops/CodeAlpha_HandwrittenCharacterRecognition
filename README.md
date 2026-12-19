# CodeAlpha — Handwritten Character Recognition

Machine Learning Internship **Task 3: Handwritten Character Recognition** for **CodeAlpha**.  
Identifies handwritten digits (`0–9`), uppercase alphabets (`A–Z`), and distinct lowercase letters using **PyTorch Convolutional Neural Networks (CNN)** trained on **EMNIST Balanced (`47` classes)**, with left-to-right **multi-character word segmentation** and a **CRNN sequence extension** (`Conv2d + BiLSTM`).

## Project Highlights

- **Image Processing & Normalization (`src/preprocess.py`)**: Automatic light/dark background inversion, noise thresholding, tight ink-box cropping, aspect-preserving resize to `20×20`, and center-of-mass alignment inside a `28×28` frame.
- **Deep Learning Models (`src/model.py`)**:
  - `HandwrittenCharCNN`: 3-stage `Conv2d + BatchNorm2d + GELU + MaxPool2d + Dropout2d` network trained with vectorized random affine augmentation (`±10°` rotation, scale, shift).
  - `HandwrittenCRNN`: `Conv2d + 2-layer Bidirectional LSTM` CTC-ready sequence model demonstrating extensibility to full word and line recognition.
- **Multi-Character Word Segmentation (`src/preprocess.py`, `src/predict.py`)**: Connected-component bounding box extraction and horizontal overlap merging to recognize full strings (e.g., `AI2026`).
- **Interactive Streamlit Drawing App (`app.py`)**: Built-in **HTML5 Drawing Canvas** (Streamlit Custom Component v2), image upload, held-out test samples, Top-5 probability chart, `28×28` normalized preview, and Model Performance dashboard.

## Benchmark Results (EMNIST Balanced — 61,346 Characters, 47 Classes)

| Metric | Score |
|---|---|
| **Best Validation Accuracy** | `89.59%` |
| **Test Accuracy (`9,202` test chars)** | `89.47%` |
| **Test Macro F1-Score** | `89.33%` |

Training curves (`reports/training_curves.png`), `47×47` normalized confusion matrix (`reports/confusion_matrix.png`), and per-class classification report (`reports/classification_report.txt`) are saved in `reports/`.

## Folder Structure

```text
CodeAlpha_HandwrittenCharacterRecognition/
├── .streamlit/config.toml
├── .vscode/
│   ├── launch.json
│   └── settings.json
├── models/
│   ├── best_cnn.pt
│   ├── history.json
│   └── metadata.joblib
├── notebooks/
│   └── Handwritten_Character_Recognition.ipynb
├── reports/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── metrics.json
│   └── training_curves.png
├── samples/                  # Held-out character & word test PNGs
├── src/
│   ├── config.py
│   ├── download_dataset.py
│   ├── model.py
│   ├── predict.py
│   ├── preprocess.py
│   └── train.py
├── tests/
│   └── test_pipeline.py
├── app.py
├── requirements.txt
└── README.md
```

## Quick Start in VS Code

1. Open `CodeAlpha_HandwrittenCharacterRecognition` in **VS Code**.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional)* Rebuild dataset cache and re-train the CNN:
   ```bash
   python -m src.train --epochs 8 --batch-size 256
   ```
4. Predict from CLI:
   ```bash
   python -m src.predict --image samples/sample_A.png
   python -m src.predict --image samples/sample_word_AI2026.png --word
   ```
5. Launch the interactive Streamlit drawing app:
   ```bash
   streamlit run app.py
   ```
6. Run unit tests:
   ```bash
   python -m pytest -v
   ```

## Push to GitHub (CodeAlpha Submission)

Create a new empty repository on GitHub named **`CodeAlpha_HandwrittenCharacterRecognition`**, then run:

```bash
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/CodeAlpha_HandwrittenCharacterRecognition.git
git branch -M main
git push -u origin main
```
