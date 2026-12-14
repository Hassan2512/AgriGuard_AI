# AgriGuard AI — Technical Audit Report

## 1. Executive Summary
This audit documents the consolidation of the six original AgriGuard AI notebooks into one reproducible master notebook (`notebooks/AgriGuard_AI_Full_Project.ipynb`), while preserving all six original notebooks unchanged as backups and aligning the Streamlit application (`app/app.py`) and documentation.

---

## 2. Issues Identified & Fixed

| # | Area | Issue Found in Original Artifacts | Resolution Implemented |
|---|---|---|---|
| 1 | **Split Inconsistency** | `02_Preprocessing.ipynb` generated a new 70/15/15 split and `tomato_splits.zip`, conflicting with the existing CSV splits (`train.csv`, `validation.csv`, `test.csv`) in `data/processed/splits/`. | Master notebook loads `train.csv` (4,637), `validation.csv` (995), and `test.csv` (995) directly from `SPLITS_DIR` without regenerating or overwriting them. |
| 2 | **Data Integrity Checks** | No automated validation of CSV splits against extracted files. | Added assertions for total count (6,627), missing files on disk, unknown labels, within-split duplicate `image_path`, and zero cross-split overlap. |
| 3 | **Colab Drive Path Typo** | `01_Data_Collection_EDA.ipynb` cell 13 output referenced `/content/mydrive/...`. | Master notebook standardizes exclusively on `/content/drive`, `BASE_DIR = '/content/drive/MyDrive/AgriGuard_AI'`, `DATASET_DIR = '/content/tomato_dataset'`, `PROCESSED_ZIP`, and `SPLITS_DIR`. |
| 4 | **MobileNetV2 Phase 2 Checkpoint Threshold** | In `04_MobileNetV2.ipynb`, Phase 2 created a fresh `ModelCheckpoint(save_best_only=True)` with `best = -inf`, risking overwriting a better Phase 1 checkpoint if Phase 2 had lower `val_accuracy`. | Set `ckpt_p2.best = max(history_p1.history['val_accuracy'])` before Phase 2 training. |
| 5 | **MobileNetV2 Grad-CAM Gradient Path** | Returning `[last_conv.output, backbone.output]` from a sub-model and passing the second output through head layers can break the `GradientTape` link to `conv_outputs` in Keras 3. | Master notebook and `app/app.py` pass `conv_outputs` from `backbone_conv_model` directly through the head layers inside `GradientTape`, guaranteeing an unbroken gradient path. |
| 6 | **PlantDoc Ambiguous `Healthy` Mapping** | `05_Model_Evaluation.ipynb` mapped PlantDoc's generic `'Tomato leaf'` folder to `'Healthy'` and mixed `train` + `test` folders. | Master notebook restricts external testing to the official `PlantDoc-Dataset/test` split and only the 3 verified disease folders, explicitly excluding `'Tomato leaf'` and skipping 4-class PlantDoc accuracy. |
| 7 | **Duplicated Setup & Redundant Extraction** | Separate notebooks repeated Drive mounting, imports, and dataset extraction. | Consolidated into one sequential Colab GPU runtime in `AgriGuard_AI_Full_Project.ipynb` with conditional extraction (only if the 4 class folders are absent in `DATASET_DIR`). |

---

## 3. Verification Performed Locally
- **Notebook JSON Validity:** Verified `AgriGuard_AI_Full_Project.ipynb` and all 6 original notebooks parse cleanly as valid `nbformat 4` JSON.
- **Backup Integrity:** Verified via MD5 checksums that all 6 original notebooks (`01`–`06`) remain 100% unchanged.
- **Forbidden Reference Check:** Verified `AgriGuard_AI_Full_Project.ipynb` contains zero references to `tomato_splits.zip` or `/content/mydrive`.
- **Python Syntax Check:** Verified `app/app.py` compiles cleanly with `py_compile`.

---

## 4. Remaining Untested Components (Pending Colab GPU Execution)
Because the local Windows environment runs Python 3.13 without TensorFlow or a CUDA GPU, the following components have **not yet been executed** and must be run in Google Colab (GPU) before final submission:
1. Full training of `Custom CNN` (`models/custom_cnn_best.keras`) and `MobileNetV2` (`models/mobilenetv2_best.keras`).
2. Test-set evaluation metrics (`test.csv`), confusion matrices, and ROC-AUC plots.
3. End-to-end Grad-CAM heatmap generation on the trained `.keras` checkpoints.
4. Optional PlantDoc 3-class disease external test in Colab.
5. Live Streamlit inference (`streamlit run app/app.py`) with the downloaded `.keras` models in a TensorFlow-installed environment.
