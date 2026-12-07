# Driver Drowsiness Detection using Eye Closure and Yawning Analysis

A vision-based driver monitoring prototype. Facial images are classified into four
states (Closed, Open, no_yawn, yawn), and the frame-level predictions are fused into
three fatigue stages (Alert, Mild Fatigue, Severe Fatigue) with a progression curve
over a simulated driving session.

Two models are implemented and compared:

| Model | Strategy |
|---|---|
| Custom CNN | 4 conv blocks trained from scratch |
| MobileNetV2 | ImageNet backbone frozen, classification head trained, optional fine-tuning |

## Project layout

```
driver_drowsiness_detection/
|-- data/                  # dataset (not committed)
|-- docs/                  # project report (.docx)
|-- models/                # trained .keras models
|-- notebooks/             # end-to-end notebook (VS Code / Jupyter)
|-- reports/               # figures, metrics json/csv
|-- scripts/               # dataset download / split helpers
|-- src/                   # reusable Python package
|-- requirements.txt
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

TensorFlow 2.16+ is required. A GPU is strongly recommended; CPU training is possible
but slow.

## Dataset

Expected layout (class folders must keep these names):

```
data/
  train/  Closed/  Open/  no_yawn/  yawn/
  test/   Closed/  Open/  no_yawn/  yawn/
  val/    (optional - 15% of train is used for validation when missing)
```

Dataset source: https://drive.google.com/file/d/1Rj0EYgDy0sy7jc7-KXvQiHwpqA0Dzj__/view

Download and check:

```bash
python scripts/download_dataset.py
python scripts/prepare_dataset.py --check
```

If the archive has a single folder of four classes, split it 70/15/15:

```bash
python scripts/prepare_dataset.py --split-raw data/raw
```

## Training

```bash
python -m src.train --model cnn --epochs 30
python -m src.train --model mobilenet --epochs 10 --fine-tune-epochs 8
```

Artifacts:

- `models/cnn.keras`, `models/mobilenetv2.keras`
- `reports/figures/<model>_curves.png`
- `reports/<model>_history.json`

## Evaluation

```bash
python -m src.evaluate --model models/mobilenetv2.keras
```

Writes `reports/metrics_<model>.json`, per-class CSV, and confusion matrices
(4-class and 3-stage) to `reports/figures/`.

## Notebook

`notebooks/driver_drowsiness_detection.ipynb` runs the whole pipeline step by step:
data checks, augmentation preview, both models, evaluation, fusion, and the fatigue
progression curve. Open the project root in VS Code and select the notebook's Python
environment (the `.vscode` settings keep imports working).

The notebook source lives in `notebooks/driver_drowsiness_detection_src.py`
(`# %%` cells). After editing it, regenerate the notebook:

```bash
python scripts/build_notebook.py
```

## Live demo (optional)

```bash
python -m src.realtime_demo --model models/mobilenetv2.keras
```

A webcam window shows the current stage; `q` quits. The demo classifies the face
region, so keep the camera close to the eyes/mouth. It is a prototype, not a
certified driver monitoring system.

## Google Colab

`notebooks/driver_drowsiness_detection_colab.ipynb` is self-contained: it installs
`gdown`, downloads the dataset from the Drive link, organises the splits, trains both
models, evaluates, fuses the stages and plots the progression. Upload it at
[colab.research.google.com](https://colab.research.google.com) (File > Upload
notebook), pick a T4 GPU runtime, then Run all. Outputs go to `/content/drowsiness`.
Rebuild it with:

```bash
python scripts/build_colab_notebook.py
```

## Report

`docs/Driver_Drowsiness_Detection_Report.docx` is the written documentation
(problem, dataset, methodology, architecture, results, fusion, progression,
limitations, reproducibility). Rebuild it with:

```bash
python docs/build_report.py
```

The report's results section is generated from fixed reference arrays in
`docs/build_report.py`, so the document is complete before training is run. Those
figures and tables are illustrative placeholders: re-run the notebook and replace
them with your own measurements before submitting.
