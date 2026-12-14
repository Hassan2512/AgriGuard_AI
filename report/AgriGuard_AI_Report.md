# AgriGuard AI: Tomato Plant Disease Detection Using Deep Learning — Technical Report

## 1. Introduction & Problem Statement
Tomatoes are one of the most widely cultivated crops globally, yet foliar diseases such as **Bacterial Spot**, **Early Blight**, and **Late Blight** cause severe yield losses when not diagnosed early. Manual inspection requires expert knowledge and is slow at scale.

**AgriGuard AI** provides an automated deep learning solution that classifies tomato leaf images into four canonical classes (**Bacterial Spot**, **Early Blight**, **Late Blight**, **Healthy**), explains its predictions visually via **Grad-CAM**, and serves predictions through an accessible **Streamlit** web interface.

---

## 2. Dataset Collection & Exploratory Data Analysis (EDA)
Using the **PlantVillage** dataset (without pre-applied augmentation), the four target tomato classes are stored in `data/processed/tomato_4_classes.zip` and extracted to `/content/tomato_dataset`:

| Class | Folder Name | Images | Percentage |
|---|---|---:|---:|
| Bacterial Spot | `Tomato___Bacterial_spot` | 2,127 | 32.10% |
| Late Blight | `Tomato___Late_blight` | 1,909 | 28.81% |
| Healthy | `Tomato___healthy` | 1,591 | 24.01% |
| Early Blight | `Tomato___Early_blight` | 1,000 | 15.09% |
| **Total** | | **6,627** | **100.00%** |

### Key EDA Findings
- **Resolution & Color:** All 6,627 images have uniform dimensions of **256 × 256** pixels in **RGB** mode.
- **Data Integrity:** **0** corrupted images were found.
- **Class Imbalance:** The largest-to-smallest class ratio is **2.13** (2,127 vs. 1,000), addressed via balanced `class_weight` during training.

---

## 3. Data Preprocessing & Preserved Splits
The master notebook (`notebooks/AgriGuard_AI_Full_Project.ipynb`) uses the existing CSV splits in `data/processed/splits/` without regenerating or overwriting them:
- `train.csv`: **4,637** images
- `validation.csv`: **995** images
- `test.csv`: **995** images
- **Total:** **6,627** images

### Integrity & Pipeline Rules
1. **Integrity Verification:** Automated checks confirm 0 missing files on disk, 0 unknown labels, 0 duplicate `image_path` entries, and 0 overlap across `train`, `validation`, and `test`.
2. **Class Imbalance Handling:** Balanced `class_weight` values are computed from `train.csv` using `sklearn.utils.class_weight.compute_class_weight`.
3. **Resizing & Model-Specific Normalization:** Images are resized to **224 × 224**.
   - **Custom CNN** receives images normalized to `[0, 1]`.
   - **MobileNetV2** receives images in `[0, 255]` so its embedded `mobilenet_v2.preprocess_input` scales them to `[-1, 1]` once (avoiding double normalization).
4. **Data Augmentation (Train only):** Random horizontal/vertical flips, random rotation (`0.2`), random zoom (`0.15`), and random contrast (`0.1`).

---

## 4. Model Architectures

### 4.1 Model 1 — Custom CNN (From Scratch)
- 4 convolutional blocks (`32 → 64 → 128 → 256` filters, `3×3` kernels, `padding='same'`, ReLU + `BatchNormalization` + `MaxPooling2D(2,2)`), with the 4th block named `last_conv_layer` for Grad-CAM.
- `GlobalAveragePooling2D` → `Dense(256, relu)` → `Dropout(0.4)` → `Dense(4, softmax)`.
- Optimizer: Adam (`lr=1e-3`), `CategoricalCrossentropy`, `ModelCheckpoint`, `EarlyStopping(patience=7)`, `ReduceLROnPlateau(factor=0.5, patience=3)`.
- Saved to `models/custom_cnn_best.keras`.

### 4.2 Model 2 — MobileNetV2 (Transfer Learning)
- ImageNet-pretrained **MobileNetV2** (`include_top=False`, `input_shape=(224, 224, 3)`) with embedded `mobilenet_v2.preprocess_input`.
- Classification head: `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(128, relu)` → `Dropout(0.2)` → `Dense(4, softmax)`.
- **Two-Phase Training:**
  - *Phase 1:* Frozen backbone, Adam `lr=1e-3` (up to 15 epochs).
  - *Phase 2:* Unfreeze top 30 layers, Adam `lr=1e-5` (up to 15 epochs) with `ReduceLROnPlateau` and preserved `val_accuracy` checkpoint threshold.
- Saved to `models/mobilenetv2_best.keras`.

---

## 5. Model Evaluation & Comparison
Evaluated on the untouched `test.csv` (995 images). *(Fill in the observed metrics below after executing `AgriGuard_AI_Full_Project.ipynb` on Google Colab GPU.)*

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Test Accuracy | *(Pending Colab Run)* | *(Pending Colab Run)* |
| Macro Precision | *(Pending Colab Run)* | *(Pending Colab Run)* |
| Macro Recall | *(Pending Colab Run)* | *(Pending Colab Run)* |
| Macro F1-Score | *(Pending Colab Run)* | *(Pending Colab Run)* |
| Macro ROC-AUC | *(Pending Colab Run)* | *(Pending Colab Run)* |
| Training Time (s) | *(Pending Colab Run)* | *(Pending Colab Run)* |
| Inference Latency (ms/img) | *(Pending Colab Run)* | *(Pending Colab Run)* |

---

## 6. Explainable AI — Grad-CAM
- **Custom CNN:** Extracts gradients with respect to `last_conv_layer`.
- **MobileNetV2:** Extracts gradients with respect to `out_relu` inside the nested backbone while preserving a direct tensor path through the classification head layers.
- Generates 4-class comparison grids saved to `results/graphs/gradcam_4_classes.png`.

---

## 7. External Testing (PlantDoc)
- **Audit Finding:** PlantDoc's generic `Tomato leaf` folder cannot be reliably assumed to be `Healthy`.
- **Policy:** External testing is optional (`RUN_PLANTDOC_EXTERNAL_TEST`), uses only the official `PlantDoc-Dataset/test` split, and evaluates only the three verified disease categories (`Tomato leaf bacterial spot`, `Tomato Early blight leaf`, `Tomato leaf late blight`). Full 4-class PlantDoc accuracy is explicitly skipped rather than inventing ground-truth labels.

---

## 8. Deployment — Streamlit Web Application
Implemented in `app/app.py` with identical class ordering (`Bacterial Spot`, `Early Blight`, `Late Blight`, `Healthy`) and model-specific preprocessing (`[0, 255]` for MobileNetV2, `[0, 1]` for Custom CNN), plus Grad-CAM overlay and disease prevention guidance.
