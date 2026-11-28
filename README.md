# IntelliInspect
### AI-Powered Steel Surface Defect Inspection

IntelliInspect is an end-to-end machine learning application designed to detect known steel surface defects and identify potential unknown anomalies using a hybrid computer vision approach.

The system combines **YOLOv8** for supervised defect detection and **PatchCore** for unsupervised anomaly detection. A FastAPI backend handles inference, while a Streamlit dashboard provides an interface for image inspection and visualization.

---

## 1. Project Overview

Steel surface defects can affect product quality, manufacturing efficiency, and reliability. Manual inspection can be time-consuming and inconsistent.

IntelliInspect explores an AI-based approach to automate steel surface inspection through:

- Detection of known defect categories.
- Experimental detection of unknown surface anomalies.
- Bounding-box visualization of detected defects.
- Anomaly heatmap visualization.
- Combined inspection results through a hybrid decision engine.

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
             YOLOv8     PatchCore
                |          |
         Known Defects   Anomaly Score
         + Bounding Box  + Anomaly Map
                \          /
                 \        /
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

Source: https://www.kaggle.com/competitions/severstal-steel-defect-detection/data

Dataset characteristics:

- 12,568 training images.
- Four defect categories.
- Grayscale steel surface images.
- Annotation information provided through Run-Length Encoding (RLE) masks.

### Data Preparation

The preprocessing workflow included:

1. Dataset inspection and exploratory data analysis.
2. RLE mask decoding.
3. Conversion of defect masks into YOLO bounding-box annotations.
4. Image-level train, validation, and test splitting.
5. Preparation of separate datasets for YOLO and PatchCore.

YOLO split:

| Split | Images |
|---|---:|
| Training | 8,797 |
| Validation | 1,885 |
| Testing | 1,886 |

PatchCore was trained using normal images and evaluated using normal and defective images.

## 5. Machine Learning Models

### A. YOLOv8 — Supervised Defect Detection

YOLOv8n was trained using pretrained weights and fine-tuned on the prepared steel defect dataset.

Training configuration:

- Model: YOLOv8n
- Epochs: 50
- Image size: 640 × 640
- Batch size: 16
- Training hardware: Google Colab T4 GPU

YOLO identifies four defect categories and generates bounding boxes with confidence scores.

**Test Performance:**

| Metric | Result |
|---|---:|
| Precision | 0.535 |
| Recall | 0.506 |
| mAP@50 | 0.501 |
| mAP@50–95 | 0.241 |

### B. PatchCore — Unsupervised Anomaly Detection

PatchCore is used as an experimental anomaly detection component to identify unusual patterns in steel surface images.

Configuration:

- Backbone: ResNet18
- Feature layer: Layer2
- Image size: 64 × 400
- Coreset sampling ratio: 0.001
- Training hardware: Kaggle T4 GPU

PatchCore generates an image-level anomaly score and a pixel-level anomaly map for visualization.

**Evaluation Results:**

| Metric | Validation | Test |
|---|---:|---:|
| AUROC | 0.5781 | 0.5891 |
| F1 | 0.6948 (F1Max) | 0.6904 (F1Score) |

The validation and test F1 values use different metric definitions and should not be treated as directly equivalent.

**Limitation:** PatchCore currently shows weak separation between normal and defective images. It is therefore treated as an experimental supporting component, not an independently reliable defect classifier.

## 6. Hybrid Decision Engine

The system combines outputs from both models.

| Condition | Inspection Result |
|---|---|
| YOLO detects a known defect | Known Defect |
| No YOLO detection, PatchCore score crosses the configured threshold | Potential Unknown Anomaly |
| Neither model flags a defect | Normal |

The PatchCore threshold was selected using validation data (approximately 0.50000054).

This is an experimental rule-based decision system and is not a calibrated industrial quality assurance decision.

## 7. Application Architecture

### Backend — FastAPI

The FastAPI backend provides:

- Image upload through the `/inspect` endpoint.
- YOLO inference.
- PatchCore inference.
- Hybrid decision generation.
- JSON response containing detection results and anomaly information.

### Frontend — Streamlit

The Streamlit dashboard provides:

- Steel image upload.
- Original image visualization.
- YOLO bounding boxes.
- PatchCore anomaly heatmap.
- Defect class and confidence information.
- Anomaly score and inspection decision.

## 8. Project Structure

```text
IntelliInspect/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── yolov8_best.pt
│   └── patchcore/
│       ├── patchcore_model.pth
│       └── patchcore_config.json
│
├── notebooks/
│   └── 01_dataset_inspection.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data/
│   ├── patchcore_loader.py
│   ├── hybrid_inference.py
│   └── api.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 9. Installation and Execution

### Prerequisites

- Python 3.10 or compatible Python version.
- Git.
- VS Code or another Python IDE.

### Step 1: Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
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

Download the trained model artifacts and place them in the `models/` directory as shown in the project structure.

### Step 4: Start the FastAPI backend

```bash
python -m uvicorn src.api:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### Step 5: Start the Streamlit frontend

Open a second terminal, activate the same virtual environment, and run:

```bash
streamlit run app.py
```

Dashboard:

http://localhost:8501

## 10. Limitations and Future Improvements

Current limitations:

- YOLO performance is moderate and requires further improvement.
- PatchCore currently has weak anomaly discrimination.
- PatchCore preprocessing should be kept consistent between training and deployment.
- The hybrid decision rules are experimental.
- The system has not been validated for real-world industrial deployment.

Potential future improvements:

- Improve YOLO detection performance through further experimentation.
- Investigate PatchCore feature extraction, image resolution, and coreset selection.
- Calibrate anomaly thresholds using representative validation data.
- Evaluate the complete system on additional steel surface images.
- Validate inference reliability under real manufacturing conditions.

## 11. Conclusion

IntelliInspect demonstrates an end-to-end computer vision workflow for steel surface defect inspection, integrating supervised object detection and experimental unsupervised anomaly detection.

The project covers dataset preparation, model training, local model integration, hybrid inference, backend development, and dashboard-based visualization.

It serves as an academic prototype demonstrating the application of machine learning and deep learning techniques to industrial quality inspection.

---

**Project:** IntelliInspect  
**Domain:** Computer Vision / Industrial AI  
**Primary Models:** YOLOv8n and PatchCore  
**Application:** FastAPI + Streamlit