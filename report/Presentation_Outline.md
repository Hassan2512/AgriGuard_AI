# AgriGuard AI — Presentation Outline & Defense Prep

## Slide-by-Slide Outline (12 Slides)

1. **Title Slide:** *AgriGuard AI: Tomato Plant Disease Detection Using Deep Learning* — Team/Author, Course, Date.
2. **Problem Statement & Motivation:** Impact of tomato diseases on crop yield; limitations of manual diagnosis; goal of fast, accessible, explainable AI screening.
3. **Project Objectives & Scope:** 4 target classes (*Healthy*, *Early Blight*, *Late Blight*, *Bacterial Spot*), end-to-end pipeline from data to Streamlit deployment.
4. **Dataset & EDA (PlantVillage):** 6,627 total images (256×256 RGB, 0 corrupted), class breakdown (2,127 Bacterial Spot, 1,909 Late Blight, 1,591 Healthy, 1,000 Early Blight), imbalance ratio 2.13. Include `class_distribution_bar.png` & `sample_images.png`.
5. **Data Preprocessing:** MD5 duplicate removal (no leakage), stratified 70/15/15 split, balanced `class_weight`, 224×224 resizing, and real-time Data Augmentation.
6. **Model 1 — Custom CNN:** 4-block CNN architecture (BatchNorm + MaxPool + GAP + Dropout), training curves (`custom_cnn_training_curves.png`).
7. **Model 2 — MobileNetV2 (Transfer Learning):** ImageNet backbone, 2-phase training (frozen head → fine-tuning top 30 layers at `1e-5`), training curves (`mobilenetv2_training_curves.png`).
8. **Model Evaluation & Comparison:** Accuracy, Precision, Recall, F1-score, ROC-AUC (`roc_auc_comparison.png`), Confusion Matrices (`models_confusion_matrices.png`), Training & Inference time.
9. **Explainable AI (Grad-CAM):** How Grad-CAM works; visual proof that the model focuses on leaf lesions rather than background (`gradcam_4_classes.png`).
10. **External Testing (PlantDoc):** Real-world field images vs. PlantVillage lab images, domain shift observations (`plantdoc_external_cm.png`).
11. **Live Demo — Streamlit App:** Screenshot/walkthrough of `app/app.py` (image upload, prediction, confidence bars, Grad-CAM overlay, prevention tips).
12. **Conclusion & Future Work:** Summary of findings, TFLite mobile deployment, multi-crop expansion, field-data fine-tuning.

---

## Common Defense Questions & Answers

1. **Why did you use `class_weight`?**
   PlantVillage has a 2.13× imbalance between Bacterial Spot (2,127) and Early Blight (1,000). Balanced class weights penalize minority-class errors more heavily so the model doesn't bias toward the majority class.
2. **Why did you check MD5 hashes before splitting?**
   To ensure no duplicate images appear in both Train and Test/Validation sets, which would cause data leakage and artificially inflate test accuracy.
3. **Why MobileNetV2 instead of a heavier model like ResNet152?**
   MobileNetV2 uses depthwise separable convolutions, giving high accuracy with far fewer parameters and fast inference—ideal for web/mobile agricultural apps.
4. **Why does accuracy drop on PlantDoc external testing?**
   PlantVillage images have controlled, uniform backgrounds, whereas PlantDoc images are taken in real fields with cluttered backgrounds, varying lighting, and multiple leaves (domain shift).
5. **What does Grad-CAM prove?**
   It verifies that the model's decisions are driven by actual disease symptoms (spots, halos, blighted regions) rather than spurious background cues.
