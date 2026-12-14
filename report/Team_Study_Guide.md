# AgriGuard AI — دليل تقسيم الشغل ومذاكرة كل Cell بالتفصيل

رابط النوتبوك على Google Colab:
- https://colab.research.google.com/drive/1HAlUKqSuribVFWWCbdauDqoAnod5fLB_#scrollTo=UY9L4jSKuWVz

---

## أولاً: تقسيم الشغل بين الفريق (للعرض والمناقشة)

### لو الفريق 4 أشخاص:
1. **العضو 1 — البيانات والـ EDA والتجهيز (Sections 0–4):**
   - يشرح فكرة المشروع والأربع فئات، حجم الداتا (6,627 صورة `256×256` RGB)، مشكلة عدم توازن الفئات (Imbalance Ratio = `2.13`)، وإزاي اتأكدنا إن مفيش Data Leakage في الـ Splits (`4637 / 995 / 995`).
   - يشرح `class_weight` والـ Data Augmentation وفرق الـ Scaling بين الموديلين.
2. **العضو 2 — Model 1: Custom CNN (Section 5):**
   - يشرح معمارية الـ CNN من الصفر (4 Conv Blocks + BatchNorm + MaxPool + GlobalAveragePooling + Dropout)، عدد الـ Parameters (`457,156`)، الـ Callbacks (`ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`)، ونتيجته (`90.65%` Test Accuracy و`1.70 ms/img`).
3. **العضو 3 — Model 2: MobileNetV2 & Evaluation (Sections 6–7):**
   - يشرح Transfer Learning على مرحلتين (Frozen Backbone بـ `lr=1e-3` ثم Fine-Tuning آخر 30 طبقة بـ `lr=1e-5`)، ليه MobileNetV2 أخف وأدق (`94.97%` Test Accuracy، `0.9953` ROC-AUC)، ويشرح Confusion Matrix وROC-AUC.
4. **العضو 4 — Grad-CAM، PlantDoc، وStreamlit Demo (Sections 8–11):**
   - يشرح فكرة الـ Explainable AI (Grad-CAM) وإزاي بيوضح إن الموديل بيركز على البقع المصابة، ويشرح نتيجة PlantDoc (`57.14%` لـ MobileNetV2 بسبب Domain Shift)، ويعمل Live Demo لتطبيق Streamlit (`app/app.py`).

*(لو الفريق 3 أشخاص: العضو 1 ياخد Sections 0–4، العضو 2 ياخد Sections 5–7، العضو 3 ياخد Sections 8–11 + Streamlit Demo.)*

---

## ثانياً: شرح تفصيلي لكل Cell في `AgriGuard_AI_Full_Project.ipynb`

| Section | Code Cell | ماذا تفعل الـ Cell؟ | سؤال متوقع في المناقشة |
|---|---|---|---|
| **1. Setup** | **Cell 1** | ربط Google Drive، تثبيت `SEED = 42`، التأكد من وجود الـ GPU (`TF 2.21.0`)، وتعريف المسارات والـ `CLASSES` بالترتيب الأبجدي. | **ليه رتبت الـ Classes بنفس الترتيب في كل حتة؟** عشان الـ indices (0,1,2,3) تفضل متطابقة بين التدريب والتقييم والـ Streamlit. |
| **2. Data Loading** | **Cell 2** | فك ضغط `tomato_4_classes.zip` في `/content/tomato_dataset` (لو مش مفكوك)، وعدّ الصور في كل فولدر والتأكد إنها `6,627` صورة. | **ليه بتفك الضغط على `/content` مش Drive؟** لأن القراءة من القرص المحلي لـ Colab أسرع بكتير في التدريب من Google Drive. |
| **3. EDA** | **Cell 3** | حساب نسب الفئات، حساب Imbalance Ratio (`2.13`)، ورسم Bar Chart وPie Chart وتخزينهم في `results/graphs/`. | **إيه أكبر وأصغر فئة؟** أكبر فئة `Bacterial Spot` (2,127) وأصغر فئة `Early Blight` (1,000). |
| **3. EDA** | **Cell 4** | عرض 4 عينات عشوائية من كل فئة، وفحص أبعاد الصور (`256×256`) واللون (`RGB`) والتأكد من عدم وجود صور تالفة (`0`). | **هل لقيت صور تالفة أو أبيض وأسود؟** لأ، كل الـ 6,627 صورة سليمة وبنفس الأبعاد `256×256` RGB. |
| **4. Preprocessing** | **Cell 5** | قراءة `train.csv` (4,637) و`validation.csv` (995) و`test.csv` (995)، والتأكد من عدم وجود ملفات ناقصة أو تكرار أو تداخل بين الـ Splits، وحساب `class_weight`. | **ليه استخدمت `class_weight`؟** لتعويض نقص صور `Early Blight` (وزنها `1.6561` مقابل `0.7785` لـ `Bacterial Spot`). |
| **4. Preprocessing** | **Cell 6** | بناء `tf.data.Dataset` مع تغيير الحجم لـ `224×224` وتطبيق Data Augmentation على الـ Train فقط، وتجهيز `train_ds_cnn` (`[0, 1]`) و`train_ds_mob` (`[0, 255]`). | **ليه ماعملناش Augmentation على Val وTest؟** لأن التقييم لازم يكون على صور حقيقية بدون تعديل لقياس الأداء الفعلي. |
| **5. Custom CNN** | **Cell 7** | بناء الموديل الأول من الصفر (4 بلوكات Conv2D + BatchNorm + MaxPool + GAP + Dense 256 + Dropout 0.4 + Softmax)، إجمالي `457,156` Parameter. | **ليه استخدمت `GlobalAveragePooling2D` بدل `Flatten`؟** بيقلل عدد الـ Parameters جداً وبيقلل الـ Overfitting. |
| **5. Custom CNN** | **Cell 8–14** | تدريب Custom CNN وحفظ أفضل نسخة (`custom_cnn_best.keras`) بناءً على `val_accuracy` (وصلت `90.55%` في Epoch 7). | **إيه فايدة `ReduceLROnPlateau`؟** بيقلل الـ Learning Rate للنص لما `val_loss` يثبت، عشان الموديل يوصل لدقة أعلى. |
| **6. MobileNetV2** | **Cell 16** | تحميل MobileNetV2 (ImageNet weights, `include_top=False`) وتجميده، وإضافة `preprocess_input` جوه الموديل + GAP + Dropout + Dense(128) + Softmax. | **ليه MobileNetV2 بياخد `[0, 255]` مش `[0, 1]`؟** لأن `mobilenet_v2.preprocess_input` مدمجة جوه الموديل وبتحول `[0, 255]` إلى `[-1, 1]`. |
| **6. MobileNetV2** | **Cell 17** | **Phase 1:** تدريب الـ Head 15 Epoch بـ `lr=1e-3` (وصل `95.48%`). **Phase 2:** فك تجميد آخر 30 طبقة والتدريب 15 Epoch بـ `lr=1e-5` (وصل `95.78%`). | **ليه `lr=1e-5` في Phase 2؟** عشان منبوظش الأوزان المتعلمة مسبقاً من ImageNet بتحديثات كبيرة. |
| **6. MobileNetV2** | **Cell 18** | حفظ سجل التدريب (`mobilenetv2_history.json`) ورسم منحنيات Accuracy وLoss مع خط فاصل لبداية الـ Fine-Tuning. | **هل حصل Overfitting؟** المنحنيات متقاربة والـ `EarlyStopping` رجع أفضل أوزان تلقائياً. |
| **7. Evaluation** | **Cell 20** | اختبار الموديلين على `test.csv` (995 صورة) وحساب Accuracy وMacro Precision/Recall/F1 وROC-AUC وزمن التنبؤ بالمللي ثانية. | **أي موديل أفضل؟** MobileNetV2 أدق (`94.97%` مقابل `90.65%`)، وCustom CNN أسرع (`1.70 ms` مقابل `6.07 ms`). |
| **7. Evaluation** | **Cell 21** | رسم وحفظ Confusion Matrices ومنحنيات ROC-AUC لكل الفئات في `results/`. | **أصعب مرض في التصنيف كان إيه؟** `Early Blight` (لأنه أقل في عدد الصور وأعراضه أحياناً بتتشابه مع `Late Blight`). |
| **8. Grad-CAM** | **Cell 23–24** | استخراج خرائط Grad-CAM من `last_conv_layer` (Custom CNN) و`out_relu` (MobileNetV2) وعرضها على صور من الـ 4 فئات. | **إيه اللي بيثبته Grad-CAM؟** إن الموديل بيركز على البقع المرضية في الورقة نفسها مش على الخلفية. |
| **9. PlantDoc** | **Cell 25** | اختبار اختياري على 28 صورة حقلية من `PlantDoc-Dataset/test` للـ 3 أمراض المؤكدة (Custom CNN: `39.29%`، MobileNetV2: `57.14%`). | **ليه استبعدنا `Tomato leaf`؟** لأنه اسم عام ومش مؤكد إنه `Healthy`، وإحنا مش بنفترض Labels مش مؤكدة. |
| **11. Summary** | **Cell 26** | عرض الجدول النهائي للمقارنة والتأكد من حفظ ملفات `.keras` وملفات النتائج. | — |
