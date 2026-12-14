# AgriGuard AI: Tomato Plant Disease Detection Using Deep Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1HAlUKqSuribVFWWCbdauDqoAnod5fLB_#scrollTo=UY9L4jSKuWVz)

AgriGuard AI is a deep learning system that classifies tomato leaf images into four categories—**Bacterial Spot**, **Early Blight**, **Late Blight**, and **Healthy**—with Explainable AI (Grad-CAM) and an interactive Streamlit web application.

## Project Structure

```text
AgriGuard_AI/
├── notebooks/
│   ├── AgriGuard_AI_Full_Project.ipynb   # Master end-to-end Colab notebook (Sections 0–11)
│   ├── 01_Data_Collection_EDA.ipynb      # Original backup
│   ├── 02_Preprocessing.ipynb            # Original backup
│   ├── 03_Custom_CNN.ipynb               # Original backup
│   ├── 04_MobileNetV2.ipynb             # Original backup
│   ├── 05_Model_Evaluation.ipynb         # Original backup
│   └── 06_GradCAM.ipynb                  # Original backup
├── models/
│   ├── custom_cnn_best.keras             # Saved by Section 5
│   └── mobilenetv2_best.keras            # Saved by Section 6
├── results/
│   ├── graphs/                           # EDA, training curves, ROC-AUC, Grad-CAM plots
│   └── confusion_matrices/               # Test & optional PlantDoc confusion matrices
├── app/
│   └── app.py                            # Streamlit web application
├── report/
│   ├── AgriGuard_AI_Report.md            # Technical project report
│   ├── Presentation_Outline.md           # Slide deck outline & defense Q&A
│   └── Technical_Audit_Report.md         # Audit of fixed issues & untested components
├── requirements.txt
└── README.md
```

## Dataset & Existing Splits (PlantVillage — 4 Tomato Classes)

| Class | Folder Name | Total Images | Share |
|---|---|---:|---:|
| Bacterial Spot | `Tomato___Bacterial_spot` | 2,127 | 32.10% |
| Late Blight | `Tomato___Late_blight` | 1,909 | 28.81% |
| Healthy | `Tomato___healthy` | 1,591 | 24.01% |
| Early Blight | `Tomato___Early_blight` | 1,000 | 15.09% |
| **Total** | | **6,627** | **100.00%** |

- **Image properties:** 256 × 256 RGB, 0 corrupted images, imbalance ratio 2.13.
- **Preserved CSV Splits** (`data/processed/splits/`):
  - `train.csv`: 4,637 images
  - `validation.csv`: 995 images
  - `test.csv`: 995 images
  - **Total:** 6,627 images (verified zero missing files, zero unknown labels, zero duplicates, zero split overlap).

## How to Run

### 1. Run the Master Notebook in Google Colab (GPU)
1. Ensure your Google Drive folder `/content/drive/MyDrive/AgriGuard_AI` contains:
   - `data/processed/tomato_4_classes.zip`
   - `data/processed/splits/train.csv`, `validation.csv`, `test.csv`
2. Open [AgriGuard_AI_Full_Project.ipynb](notebooks/AgriGuard_AI_Full_Project.ipynb) in Google Colab with a **GPU** runtime and run Sections 1–11 sequentially.

### 2. Run the Streamlit Web App Locally
1. Place the trained `mobilenetv2_best.keras` and/or `custom_cnn_best.keras` into `AgriGuard_AI/models/`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the app:
   ```bash
   streamlit run app/app.py
   ```
