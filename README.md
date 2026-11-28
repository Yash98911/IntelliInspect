# IntelliInspect
### AI-Powered Steel Surface Defect Inspection

<p align="center">
  <strong>An End-to-End Computer Vision System for Automated Industrial Surface Inspection</strong>
</p>

<p align="center">
  <a href="https://intelliinspect-jekcr7c8meobeamrmfljvd.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/YOLOv8-Object%20Detection-7B68EE?style=for-the-badge" alt="YOLOv8"/>
  <img src="https://img.shields.io/badge/Streamlit-Deployment-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
</p>

---

## 1. Project Overview

**IntelliInspect** is an AI-powered steel surface inspection system that combines supervised object detection and unsupervised anomaly detection to identify defects and highlight potentially abnormal surface patterns.

Traditional industrial inspection often relies on manual visual examination, which can be time-consuming and inconsistent. IntelliInspect explores how computer vision and deep learning can support automated quality inspection through an integrated inference pipeline.

The system combines two complementary approaches:

- **YOLOv8n:** Detects and localizes known steel surface defect categories using bounding boxes.
- **PatchCore:** Performs experimental anomaly detection by identifying deviations from learned normal surface patterns.

A rule-based hybrid decision engine combines their outputs to generate an inspection result through an interactive Streamlit dashboard.

<p align="center">
  <a href="https://intelliinspect-jekcr7c8meobeamrmfljvd.streamlit.app/">
    <strong>Explore the Live Application →</strong>
  </a>
</p>

---

## 2. Key Features

| Feature | Description |
|---|---|
| Known Defect Detection | Identifies four categories of steel surface defects using YOLOv8 |
| Bounding Box Localization | Displays detected defect regions with confidence scores |
| Anomaly Detection | Uses PatchCore to identify potentially unusual surface patterns |
| Anomaly Heatmap | Visualizes spatial anomaly responses over the original image |
| Hybrid Decision Engine | Combines detection and anomaly outputs using rule-based logic |
| Interactive Dashboard | Provides image upload, inference results, metrics and visualizations |
| End-to-End Workflow | Integrates data preparation, model training, evaluation and deployment |

---

## 3. System Architecture

The deployed application follows a direct-inference architecture. Streamlit invokes the hybrid inference module, which loads and executes the trained models.

```mermaid
flowchart TD
    A["Steel Surface Image"] --> B["Streamlit Dashboard"]
    B --> C["Image Preprocessing"]
    C --> D["Hybrid Inference Module"]

    D --> E["YOLOv8n"]
    D --> F["PatchCore"]

    E --> G["Known Defect Detections"]
    F --> H["Anomaly Score & Heatmap"]

    G --> I["Hybrid Decision Engine"]
    H --> I

    I --> J["Inspection Classification"]
    J --> K["Result Visualization"]
```

### Inference Pipeline

1. The user uploads a steel surface image through the Streamlit interface.
2. The image is passed to the hybrid inference module.
3. YOLOv8 predicts known defect classes, confidence scores and bounding boxes.
4. PatchCore generates an anomaly score and anomaly map.
5. The hybrid decision engine evaluates both model outputs.
6. The application displays the inspection result and corresponding visualizations.

---

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch, Torchvision |
| Object Detection | YOLOv8, Ultralytics |
| Anomaly Detection | PatchCore, Anomalib |
| Image Processing | OpenCV, Pillow, NumPy |
| Data Analysis | Pandas, Matplotlib, Seaborn |
| Model Evaluation | Scikit-learn |
| Backend API | FastAPI |
| Frontend | Streamlit |
| Development Environment | VS Code, Google Colab, Kaggle |

---

## 5. Dataset and Data Engineering

**Dataset:** Severstal Steel Defect Detection

**Source:** [Kaggle – Severstal Steel Defect Detection](https://www.kaggle.com/competitions/severstal-steel-defect-detection/data)

The project uses the Severstal dataset, consisting of 12,568 steel surface images with annotations for four defect categories.

### Dataset Characteristics

| Attribute | Description |
|---|---|
| Total Images | 12,568 |
| Defect Categories | 4 |
| Image Type | Grayscale |
| Annotation Format | Run-Length Encoding (RLE) |
| Data Source | Kaggle |

### Data Preparation Workflow

The original dataset provides defect annotations as RLE-encoded segmentation masks. These annotations were transformed into formats suitable for the selected models.

The preprocessing workflow included:

1. Dataset inspection and exploratory data analysis.
2. RLE decoding to reconstruct defect masks.
3. Conversion of segmentation masks into YOLO bounding-box annotations using connected components.
4. Image-level dataset splitting.
5. Preparation of separate datasets for supervised defect detection and anomaly detection.

### YOLO Dataset Split

| Dataset Split | Images | Percentage |
|---|---:|---:|
| Training | 8,797 | 70% |
| Validation | 1,885 | 15% |
| Testing | 1,886 | 15% |
| **Total** | **12,568** | **100%** |

---

## 6. Model Development and Evaluation

### 6.1 YOLOv8n – Supervised Defect Detection

YOLOv8n was selected for detecting and localizing known steel surface defects.

The model was initialized using pretrained weights and fine-tuned on the prepared YOLO dataset.

**Training Configuration**

| Parameter | Configuration |
|---|---|
| Model | YOLOv8n |
| Pretrained Weights | YOLOv8n |
| Epochs | 50 |
| Batch Size | 16 |
| Image Size | 640 × 640 |
| Training Environment | Google Colab T4 GPU |

**Test Set Performance**

| Evaluation Metric | Result |
|---|---:|
| Precision | 0.535 |
| Recall | 0.506 |
| mAP@50 | 0.501 |
| mAP@50–95 | 0.241 |

**Class-wise mAP@50**

| Defect Class | mAP@50 |
|---|---:|
| Class 1 | 0.451 |
| Class 2 | 0.319 |
| Class 3 | 0.609 |
| Class 4 | 0.626 |

The trained model predicts defect categories and provides bounding-box coordinates and confidence scores for detected regions.

### 6.2 PatchCore – Experimental Anomaly Detection

PatchCore was implemented as a complementary anomaly detection approach.

Unlike supervised object detection, PatchCore learns representative feature patterns from normal surface images and uses feature-distance comparisons to identify potentially abnormal regions.

**Model Configuration**

| Parameter | Configuration |
|---|---|
| Model | PatchCore |
| Backbone | ResNet18 |
| Feature Extraction Layer | Layer2 |
| Input Image Size | 64 × 400 |
| Coreset Sampling Ratio | 0.001 |
| Framework | Anomalib 2.7.1 |
| Training Environment | Kaggle T4 GPU |

**Evaluation Results**

| Metric | Validation | Test |
|---|---:|---:|
| AUROC | 0.5781 | 0.5891 |
| F1 Metric | F1Max: 0.6948 | F1Score: 0.6904 |

*Note: Validation F1Max and test F1Score are reported using different metric definitions and should not be interpreted as directly comparable.*

PatchCore currently demonstrates limited discrimination between normal and defective images. Its anomaly scores and heatmaps are therefore treated as experimental supporting outputs rather than independently reliable defect classifications.

---

## 7. Hybrid Decision Engine

The hybrid decision engine combines the outputs of YOLOv8 and PatchCore using predefined decision rules.

### Decision Logic

| Condition | Final Inspection Result |
|---|---|
| YOLO detects a known defect | Known Defect |
| No YOLO detection and PatchCore score exceeds the configured threshold | Potential Unknown Anomaly |
| Neither model flags a defect | Normal |

**PatchCore Decision Threshold:** Approximately 0.50000054, selected using validation data.

### Why a Hybrid Approach?

The two models address different aspects of visual inspection:

- YOLOv8 identifies predefined defect categories and their locations.
- PatchCore provides an additional anomaly signal that may highlight unusual surface regions.
- The decision engine combines both outputs into a single inspection result.

The hybrid approach is experimental and does not represent a calibrated industrial quality-control system.

---

## 8. Application Interface

The Streamlit dashboard provides an interactive interface for inspecting steel surface images.

### Inspection Workflow

1. Upload an image in JPG, JPEG or PNG format.
2. Initiate inspection using the Run Inspection button.
3. View the YOLO detection count and detected classes.
4. Examine the PatchCore anomaly score.
5. Review the final hybrid inspection decision.
6. Visualize the original image, YOLO bounding boxes and PatchCore anomaly heatmap.

### Visualization Outputs

| Visualization | Purpose |
|---|---|
| Original Image | Displays the uploaded steel surface |
| YOLO Detection | Highlights predicted defect regions |
| PatchCore Heatmap | Shows spatial anomaly responses |
| Inspection Summary | Presents model outputs and final decision |

---

## 9. Repository Structure

```text
IntelliInspect/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_dataset_inspection.ipynb
│
├── models/
│   ├── yolov8_best.pt
│   └── patchcore/
│       ├── patchcore_model.pth
│       └── patchcore.json
│
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── hybrid_inference.py
│   ├── patchcore_loader.py
│   └── test_patchcore.py
│
├── app.py
├── start.py
├── requirements.txt
├── packages.txt
├── .gitignore
└── README.md
```

*The dataset files are excluded from the Git repository. Trained model artifacts are maintained under the `models/` directory.*

---


## 📓 Project Notebooks

The complete development workflow is documented in the following notebooks:

1. [Dataset Inspection & Preprocessing](notebooks/01_dataset_inspection.ipynb)
2. [YOLOv8 Model Training & Evaluation](notebooks/02_yolov8_training.ipynb)
3. [PatchCore Anomaly Detection](notebooks/03_patchcore_training.ipynb)



## 10. Installation and Local Execution

### Prerequisites

- Python 3.12
- Git
- VS Code or another Python development environment

### Step 1: Clone the Repository

```bash
git clone https://github.com/Yash98911/IntelliInspect.git
cd IntelliInspect
```

### Step 2: Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Launch the Streamlit Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

The trained model artifacts are included in the repository. No separate model download is required.

---

## 11. Deployment

The application is deployed using **Streamlit Community Cloud**.

**Live Application:**

[https://intelliinspect-jekcr7c8meobeamrmfljvd.streamlit.app/](https://intelliinspect-jekcr7c8meobeamrmfljvd.streamlit.app/)

The deployed Streamlit application directly executes the inference module. FastAPI components are retained in the repository for optional local API-based execution and are not required for the current Streamlit deployment.

---

## 12. Limitations and Considerations

IntelliInspect is an experimental computer vision project developed to explore AI-based industrial surface inspection.

The following limitations should be considered:

- YOLOv8 demonstrates moderate detection performance on the selected test split.
- PatchCore has limited anomaly discrimination, with a test AUROC of 0.5891.
- PatchCore preprocessing must remain consistent between training and inference for reliable evaluation.
- The hybrid decision engine uses rule-based logic rather than a separately trained fusion model.
- The system has not been validated under real manufacturing production conditions.
- Individual inspection results should not be interpreted as proof of industrial reliability.

---

## 13. Future Scope

Potential directions for further development include:

- Improving YOLOv8 detection performance through additional experimentation.
- Investigating PatchCore feature extraction and memory-bank optimization.
- Improving preprocessing consistency across training and inference.
- Evaluating anomaly thresholds on representative validation datasets.
- Testing the system on additional steel surface images.
- Conducting further validation under real industrial inspection conditions.

---

## 14. Conclusion

IntelliInspect demonstrates an end-to-end computer vision workflow for steel surface defect inspection by integrating supervised object detection, experimental anomaly detection and a rule-based hybrid decision engine.

The project covers the complete development lifecycle, including dataset exploration, annotation transformation, model training, evaluation, inference integration, visualization and cloud deployment.

It provides a practical exploration of how deep learning and computer vision techniques can be applied to industrial quality inspection.

---

<p align="center">
  <strong>IntelliInspect</strong><br/>
  Computer Vision | Industrial AI | Automated Quality Inspection
  <br/><br/>
  <a href="https://intelliinspect-jekcr7c8meobeamrmfljvd.streamlit.app/">Live Demo</a>
  &nbsp;•&nbsp;
  <a href="https://github.com/Yash98911/IntelliInspect">GitHub Repository</a>
  &nbsp;•&nbsp;
  <a href="https://www.kaggle.com/competitions/severstal-steel-defect-detection/data">Dataset</a>
</p>
