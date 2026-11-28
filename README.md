# IntelliInspect
### AI-Powered Steel Surface Defect Inspection

IntelliInspect is an end-to-end computer vision application designed to detect known steel surface defects and identify potential unknown anomalies using a hybrid deep learning approach.

The system combines **YOLOv8** for supervised defect detection and **PatchCore** for experimental unsupervised anomaly detection. A FastAPI backend handles model inference, while a Streamlit dashboard provides image inspection and visualization.

---

## 1. Project Overview

Steel surface defects can affect product quality, manufacturing efficiency, and reliability. Manual inspection can be time-consuming and inconsistent.

IntelliInspect explores an AI-based approach to automate steel surface inspection through:

- Detection of known defect categories.
- Experimental identification of unknown surface anomalies.
- Bounding-box visualization of detected defects.
- Anomaly heatmap visualization.
- Combined inspection results using a rule-based hybrid decision engine.

## 2. System Architecture

```text
             Steel Surface Image
                      |
                 Image Upload
                      |
                FastAPI Backend
                      |
                Hybrid Inference
                   /       \
                  /         \
              YOLOv8      PatchCore
                |             |
          Known Defects   Anomaly Score
          + Bounding Box  + Anomaly Map
                  \         /
                   \       /
                Decision Engine
                      |
               Inspection Result
                      |
              Streamlit Dashboard
```

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | NumPy, Pandas, OpenCV |
| Deep Learning | PyTorch, Torchvision |
| Object Detection | YOLOv8, Ultralytics |
| Anomaly Detection | PatchCore, Anomalib |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Visualization | Matplotlib |
| Development | VS Code, Google Colab, Kaggle |

## 4. Dataset

**Dataset:** Severstal Steel Defect Detection

**Source:** [Kaggle - Severstal Steel Defect Detection](https://www.kaggle.com/competitions/severstal-steel-defect-detection/data)

Dataset characteristics:

- 12,568 training images.
- Four defect categories.
- Grayscale steel surface images.
- Defect annotations provided through Run-Length Encoding (RLE) masks.

### Data Preparation

The preprocessing workflow included:

1. Dataset inspection and exploratory data analysis.
2. RLE mask decoding.
3. Conversion of defect masks into YOLO bounding-box annotations.
4. Image-level train, validation, and test splitting.
5. Preparation of separate datasets for YOLO and PatchCore.

### YOLO Dataset Split

| Split | Images |
|---|---:|
| Training | 8,797 |
| Validation | 1,885 |
| Testing | 1,886 |
| **Total** | **12,568** |

PatchCore was trained using normal images and evaluated using normal and defective images.

The dataset itself is not included in this repository. Download it from Kaggle and prepare the directory structure before running dataset-related notebooks or reproducing training.

## 5. Machine Learning Models

### A. YOLOv8 — Supervised Defect Detection

YOLOv8n was initialized with pretrained weights and fine-tuned on the prepared steel defect dataset.

**Training Configuration**

- Model: YOLOv8n
- Epochs: 50
- Image size: 640 × 640
- Batch size: 16
- Training hardware: Google Colab T4 GPU

YOLO identifies four defect categories and generates bounding boxes with confidence scores.

**Test Performance**

| Metric | Result |
|---|---:|
| Precision | 0.535 |
| Recall | 0.506 |
| mAP@50 | 0.501 |
| mAP@50–95 | 0.241 |

### B. PatchCore — Unsupervised Anomaly Detection

PatchCore is used as an experimental anomaly detection component to identify unusual patterns in steel surface images.

**Configuration**

- Backbone: ResNet18
- Feature layer: Layer2
- Image size: 64 × 400
- Coreset sampling ratio: 0.001
- Training hardware: Kaggle T4 GPU

PatchCore generates an image-level anomaly score and a pixel-level anomaly map for visualization.

**Evaluation Results**

| Metric | Validation | Test |
|---|---:|---:|
| AUROC | 0.5781 | 0.5891 |
| F1 | 0.6948 (F1Max) | 0.6904 (F1Score) |

The validation and test F1 values use different metric definitions and should not be treated as directly equivalent.

**Important limitation:** The PatchCore model currently shows weak separation between normal and defective images. It is therefore treated as an experimental supporting component, not an independently reliable defect classifier.

The PatchCore held-out test split was generated from the combined original validation and test folders. It should not be interpreted as an untouched original competition test partition.

## 6. Hybrid Decision Engine

The system combines outputs from both models using a simple rule-based approach.

| Condition | Inspection Result |
|---|---|
| YOLO detects a known defect | Known Defect |
| No YOLO detection, PatchCore score crosses the configured threshold | Potential Unknown Anomaly |
| Neither model flags a defect | Normal |

The PatchCore threshold was selected using validation data:

`0.50000054`

This is an experimental decision system, not a calibrated industrial quality assurance solution.

## 7. Application Architecture

### Backend — FastAPI

The FastAPI backend provides:

- Image upload through the `/inspect` endpoint.
- YOLO inference.
- PatchCore inference.
- Hybrid decision generation.
- JSON responses containing detection results and anomaly information.

### Frontend — Streamlit

The Streamlit dashboard provides:

- Steel surface image upload.
- Original image visualization.
- YOLO bounding-box visualization.
- PatchCore anomaly heatmap.
- Defect class and confidence information.
- Anomaly score and inspection decision.

## 8. Repository Structure

```text
IntelliInspect/
│
├── models/
│   ├── yolov8_best.pt
│   └── patchcore/
│       ├── patchcore_model.pth
│       └── patchcore.json
│
├── notebooks/
│   └── 01_dataset_inspection.ipynb
│
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── hybrid_inference.py
│   ├── patchcore_loader.py
│   └── test_patchcore.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

**Note:** Dataset files and generated processed data are excluded from GitHub to keep the repository lightweight. Trained model artifacts are included.

## 9. Installation and Execution

### Prerequisites

- Python environment compatible with the project dependencies.
- Git.
- VS Code or another Python IDE.

### Step 1: Clone the repository

```bash
git clone https://github.com/Yash98911/IntelliInspect.git
cd IntelliInspect
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

The trained YOLO and Patch