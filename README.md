# 🩻 RadiaSense — Explainable Medical Diagnostic Imaging & Radiology Triage

[![Live Demo](https://img.shields.io/badge/🚀_Live_Interactive_App-Streamlit_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://radiasense-imaging.streamlit.app)

> **🌐 Live Cloud Deployment:** **[https://radiasense-imaging.streamlit.app](https://radiasense-imaging.streamlit.app)**


Note: Hosted on Streamlit Community Cloud free tier—if an app has hibernated due to inactivity, click "Yes, get this app back up!" and wait ~30 seconds for the container to boot.


[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=flat-square&logo=fastapi)](api.py)
[![Streamlit](https://img.shields.io/badge/Streamlit-Clinical_UI-FF4B4B?style=flat-square&logo=streamlit)](app.py)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet50_%2B_ViT-EE4C2C?style=flat-square&logo=pytorch)](src/model.py)
[![Explainability](https://img.shields.io/badge/XAI-GradCAM_%2B_GradCAM%2B%2B-38BDF8?style=flat-square)](src/explain.py)

**RadiaSense** is an end-to-end, production-grade **Explainable Medical Diagnostic Imaging & Radiology Triage** platform supporting dual-modality screening across **Chest X-Ray** (`Normal` vs. `Pneumonia / Pathology`) and **Brain MRI** (`No Tumor`, `Glioma`, `Meningioma`, `Pituitary Tumor`). It pairs **ResNet50 (CNN)** and **Vision Transformer (`vit_tiny_patch16_224` via `timm`)** backbones with **spatial abnormality localization**, **Grad-CAM / Grad-CAM++** visual saliency overlays, **automated structured radiology reports**, a **FastAPI inference microservice**, and a **Streamlit Clinical Radiology Command Center** with simulated HIPAA audit logging.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["Input Scan<br/>(Chest X-Ray / Brain MRI)"] --> B["Medical Preprocessing<br/>(224x224 Resize, CLAHE, Norm)"]
    B --> C{"Modality Router<br/>(Auto-Detect / Manual)"}
    C --> D["ResNet50 CNN<br/>(layer4 + Seg Decoder)"]
    C --> E["Vision Transformer<br/>(timm ViT blocks + Seg Decoder)"]
    D --> F["Dual-Backbone Fusion<br/>& Triage Decision"]
    E --> F
    D --> G["Explainability Engine<br/>(Grad-CAM / Grad-CAM++)"]
    E --> G
    F --> H["Abnormality Localization<br/>(Mask, Contour, BBox, Region)"]
    H --> I["Structured Report NLG<br/>(Findings, Impression, Next Steps)"]
    G --> J["FastAPI Microservice<br/>(/health, /diagnose)"]
    I --> J
    G --> K["Streamlit Command Center<br/>(Side-by-Side Viewer + HIPAA Log)"]
    I --> K
```

### Dual-Modality Diagnostic & XAI Flow

```mermaid
sequenceDiagram
    participant C as Clinician / Client
    participant P as Data Loader (CLAHE)
    participant M as ResNet50 + ViT Ensemble
    participant X as Grad-CAM / Grad-CAM++
    participant R as Report & HIPAA Logger

    C->>P: Upload Scan or Pick Sample
    P->>M: 224x224 CLAHE-Normalized Tensor
    M-->>X: Class Logits + Spatial Seg Mask
    X-->>C: High-Res Heatmap + BBox Overlay
    M-->>R: Probabilities + Anatomical Centroid
    R-->>C: Structured Report + SHA-256 Audit Entry
```

---

## 📊 Model KPI Benchmarks

Evaluated on held-out stratified validation and test splits against production targets (**Validation Accuracy > 88%**, **ROC-AUC > 0.92**):

| Modality | Backbone | Val Accuracy | Test Accuracy | Val ROC-AUC | Test ROC-AUC | Dice Localization | BLEU-4 Report | Avg Latency (CPU) | Weight Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chest X-Ray** | **ResNet50 (`layer4`)** | **94.44%** | 88.89% | **0.9846** | 0.9877 | 0.5000 | 0.7012 | 54.3 ms | 49.73 MB |
| **Chest X-Ray** | **ViT (`vit_tiny_patch16_224`)** | **91.67%** | 97.22% | **0.9815** | 1.0000 | **0.7463** | **0.7201** | **15.4 ms** | **11.19 MB** |
| **Brain MRI** | **ResNet50 (`layer4`)** | **100.00%** | 91.67% | **1.0000** | 0.9959 | 0.5587 | 0.8025 | 54.5 ms | 49.73 MB |
| **Brain MRI** | **ViT (`vit_tiny_patch16_224`)** | **100.00%** | 100.00% | **1.0000** | 1.0000 | **0.7299** | **0.8200** | **15.0 ms** | **11.19 MB** |

### Visual Explainability & KPI Comparisons

| Chest X-Ray Grad-CAM / Grad-CAM++ Benchmark | Brain MRI Grad-CAM / Grad-CAM++ Benchmark |
| :---: | :---: |
| ![CXR Benchmark](assets/cxr_gradcam_benchmark.png) | ![MRI Benchmark](assets/mri_gradcam_benchmark.png) |

![Model Validation KPIs](assets/kpi_benchmark_chart.png)

---

## 📁 Repository Structure

```text
RadiaSense-Diagnostic-Imaging/
├── app.py                              # Streamlit Clinical Radiology Command Center
├── api.py                              # FastAPI diagnostic microservice (GET /health, POST /diagnose)
├── Dockerfile                          # Production container (headless OpenCV + Streamlit/FastAPI)
├── requirements.txt                    # Cloud-compatible dependencies (opencv-python-headless)
├── README.md                           # Architecture, KPI tables, and usage guide
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # CLAHE preprocessing, Kaggle loader / phantom generator, splits
│   ├── model.py                        # ResNet50 & ViT dual-head models, Dice/BLEU-4, training CLI
│   └── explain.py                      # Grad-CAM & Grad-CAM++ overlays + assets benchmark generator
├── data/
│   └── sample_images/                  # 8 ready-to-test Chest X-Ray & Brain MRI samples + manifest.json
├── models/                             # Lightweight fp16 serialized weights & benchmark_metrics.json
├── assets/                             # Saved Grad-CAM comparison panels & KPI benchmark plots
└── notebooks/
    └── radiasense_pipeline.ipynb       # Interactive training, evaluation & XAI notebook
```

---

## 🚀 Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Clinical Radiology Command Center
Ready-to-test sample scans (`data/sample_images/`) and trained fp16 model weights (`models/`) are included out of the box:
```bash
streamlit run app.py
```

### 3. Run the FastAPI Diagnostic Microservice
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Example API calls:
```bash
# Health check
curl http://localhost:8000/health

# Run diagnostic inference with auto modality detection & Grad-CAM++ overlay
curl -X POST "http://localhost:8000/diagnose?modality=auto&backbone=ensemble&cam_method=gradcam%2B%2B" \
  -F "file=@data/sample_images/mri_glioma_01.png"
```

### 4. Retrain Models & Regenerate XAI Benchmarks (Optional)
```bash
python -m src.data_loader   # Export sample images & verify splits
python -m src.model         # Train ResNet50 + ViT and compute KPI benchmarks
python -m src.explain       # Regenerate Grad-CAM & KPI visuals in assets/
```

### 5. Docker Deployment
```bash
docker build -t radiasense:latest .

# Launch Streamlit Command Center (port 8501)
docker run -p 8501:8501 radiasense:latest

# Or launch FastAPI Microservice (port 8000)
docker run -p 8000:8000 radiasense:latest uvicorn api:app --host 0.0.0.0 --port 8000
```

---

## ⚠️ Clinical & Compliance Notice
RadiaSense is an AI research and clinical triage decision-support prototype. All automated findings, segmentation masks, and simulated HIPAA audit logs are intended for engineering evaluation and workflow demonstration and must not replace board-certified radiologist interpretation in clinical practice.
