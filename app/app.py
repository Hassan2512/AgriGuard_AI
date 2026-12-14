import os
import numpy as np
import streamlit as st
from PIL import Image

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

st.set_page_config(
    page_title="AgriGuard AI — Tomato Disease Detector",
    page_icon="🍅",
    layout="wide",
)

# Canonical class order (alphabetical, matching image_dataset_from_directory)
CLASS_NAMES = [
    "Bacterial Spot",
    "Early Blight",
    "Late Blight",
    "Healthy",
]

DISEASE_INFO = {
    "Healthy": {
        "status": "Healthy Leaf",
        "severity": "None",
        "summary": "The tomato leaf appears healthy with uniform green coloration and no visible necrotic lesions or spots.",
        "symptoms": [
            "Even green leaf surface with no dark rings or water-soaked patches.",
            "No yellowing (chlorosis) halos around spots.",
        ],
        "prevention": [
            "Maintain consistent watering at the base of the plant (avoid overhead irrigation).",
            "Ensure good air circulation through proper plant spacing and pruning.",
            "Continue routine weekly leaf inspections to catch early signs of stress or disease.",
        ],
    },
    "Bacterial Spot": {
        "status": "Infected — Bacterial Spot (Xanthomonas spp.)",
        "severity": "Moderate to High",
        "summary": "A bacterial infection favored by warm, wet, and humid conditions that spreads rapidly via splashing water.",
        "symptoms": [
            "Small, dark, water-soaked circular spots on leaves that may turn dark brown or black.",
            "Yellow halos may appear around lesions; severely affected leaves turn yellow and drop.",
        ],
        "prevention": [
            "Avoid overhead watering and do not work with plants while foliage is wet.",
            "Remove and destroy severely infected leaves; sanitize pruning tools.",
            "Use certified disease-free seeds/transplants and practice 2–3 year crop rotation.",
            "Consult a local agricultural extension service regarding copper-based bactericides if needed.",
        ],
    },
    "Early Blight": {
        "status": "Infected — Early Blight (Alternaria solani)",
        "severity": "Moderate",
        "summary": "A common fungal disease typically starting on older, lower leaves and progressing upward.",
        "symptoms": [
            "Dark brown to black lesions with characteristic concentric rings ('target' or 'bullseye' pattern).",
            "Yellowing tissue surrounding the spots, leading to premature defoliation.",
        ],
        "prevention": [
            "Prune lower leaves near the soil and apply organic mulch to reduce soil splash.",
            "Water at the root zone early in the day so foliage dries quickly.",
            "Rotate crops away from nightshades (tomato, potato, eggplant) for at least 2 years.",
            "Consult an agronomist for appropriate preventative fungicide schedules if persistent.",
        ],
    },
    "Late Blight": {
        "status": "Infected — Late Blight (Phytophthora infestans)",
        "severity": "High (Urgent Attention)",
        "summary": "A destructive oomycete disease that spreads very rapidly in cool, wet weather and can devastate crops.",
        "symptoms": [
            "Large, irregular, water-soaked pale-green to dark-brown/purplish blotches on leaves.",
            "White, fuzzy mold growth may be visible on the underside of leaves in humid conditions.",
        ],
        "prevention": [
            "Act quickly: isolate and remove infected plants/foliage to protect nearby healthy plants (do not compost).",
            "Avoid overhead irrigation and maximize airflow between plants.",
            "Monitor local blight forecasts and seek guidance from agricultural specialists on protective treatments.",
        ],
    },
}

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))


def discover_models():
    if not os.path.exists(MODELS_DIR):
        return {}
    found = {}
    preferred = [
        ("MobileNetV2 (Transfer Learning)", "mobilenetv2_best.keras"),
        ("Custom CNN", "custom_cnn_best.keras"),
    ]
    for label, fname in preferred:
        fpath = os.path.join(MODELS_DIR, fname)
        if os.path.exists(fpath):
            found[label] = fpath
    for fname in sorted(os.listdir(MODELS_DIR)):
        if fname.endswith((".keras", ".h5")) and fname not in {f for _, f in preferred}:
            found[fname] = os.path.join(MODELS_DIR, fname)
    return found


@st.cache_resource
def load_keras_model(model_path: str):
    return tf.keras.models.load_model(model_path)


def compute_gradcam(img_batch: np.ndarray, model, is_mobilenet: bool):
    """Generate a Grad-CAM heatmap for either MobileNetV2 or Custom CNN."""
    import matplotlib

    if is_mobilenet:
        backbone = None
        backbone_idx = None
        for idx, layer in enumerate(model.layers):
            if isinstance(layer, tf.keras.Model) and "mobilenetv2" in layer.name.lower():
                backbone = layer
                backbone_idx = idx
                break
        if backbone is None:
            return None

        last_conv = backbone.get_layer("out_relu")
        backbone_conv_model = tf.keras.Model(backbone.inputs, last_conv.output)

        with tf.GradientTape() as tape:
            x = tf.cast(img_batch, tf.float32)
            for layer in model.layers[1:backbone_idx]:
                x = layer(x)
            conv_outputs = backbone_conv_model(x, training=False)
            tape.watch(conv_outputs)
            x_head = conv_outputs
            for layer in model.layers[backbone_idx + 1 :]:
                x_head = layer(x_head, training=False)
            preds = x_head
            pred_idx = tf.argmax(preds[0])
            class_channel = preds[:, pred_idx]
    else:
        try:
            last_conv = model.get_layer("last_conv_layer")
        except ValueError:
            conv_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
            if not conv_layers:
                return None
            last_conv = conv_layers[-1]

        grad_model = tf.keras.Model(model.inputs, [last_conv.output, model.output])
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_batch)
            pred_idx = tf.argmax(preds[0])
            class_channel = preds[:, pred_idx]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return None
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap_np = heatmap.numpy()

    jet = matplotlib.colormaps["jet"] if hasattr(matplotlib, "colormaps") else matplotlib.cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    heatmap_uint8 = np.uint8(255 * heatmap_np)
    jet_heatmap = jet_colors[heatmap_uint8]
    jet_img = Image.fromarray(np.uint8(jet_heatmap * 255)).resize((224, 224))
    return np.array(jet_img, dtype=np.float32)


def main():
    st.title("🍅 AgriGuard AI — Tomato Leaf Disease Detection")
    st.markdown(
        "Upload a tomato leaf image to classify it into **Healthy**, **Early Blight**, "
        "**Late Blight**, or **Bacterial Spot**, view confidence scores, and inspect Grad-CAM explanations."
    )

    with st.sidebar:
        st.header("⚙️ Settings")
        available_models = discover_models()

        if not TF_AVAILABLE:
            st.error("TensorFlow is not installed in this Python environment.")
            st.info("Install dependencies with:\n`pip install -r requirements.txt`")
        elif not available_models:
            st.warning("No trained models found in `models/`.")
            st.info(
                "Run notebooks `03_Custom_CNN.ipynb` and `04_MobileNetV2.ipynb` in Google Colab, "
                "then place `mobilenetv2_best.keras` and/or `custom_cnn_best.keras` into `AgriGuard_AI/models/`."
            )
        else:
            selected_model_name = st.selectbox("Select Model", list(available_models.keys()))
            show_gradcam = st.checkbox("Show Grad-CAM Heatmap", value=True)

        st.markdown("---")
        st.subheader("Supported Classes")
        for cls in CLASS_NAMES:
            st.markdown(f"- **{cls}**")

    uploaded_file = st.file_uploader(
        "Upload a Tomato Leaf Image (JPG / JPEG / PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.info("👆 Upload a tomato leaf image above to get started.")
        return

    image = Image.open(uploaded_file).convert("RGB")
    resized_img = image.resize((224, 224))
    img_array = np.array(resized_img, dtype=np.float32)

    col_img, col_res = st.columns([1, 1.3])

    with col_img:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    if not TF_AVAILABLE or not available_models:
        with col_res:
            st.warning(
                "Model inference is unavailable until TensorFlow is installed and a trained `.keras` model "
                "is placed in `AgriGuard_AI/models/`."
            )
        return

    model_path = available_models[selected_model_name]
    model = load_keras_model(model_path)
    is_mobilenet = "mobilenet" in selected_model_name.lower() or "mobilenet" in os.path.basename(model_path).lower()

    model_input = np.expand_dims(img_array, axis=0)
    if not is_mobilenet:
        model_input = model_input / 255.0

    probs = model.predict(model_input, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx]) * 100.0
    info = DISEASE_INFO[pred_class]

    with col_res:
        st.subheader("Prediction Result")
        if pred_class == "Healthy":
            st.success(f"**{pred_class}** — Confidence: **{confidence:.2f}%**")
        else:
            st.error(f"**{pred_class}** — Confidence: **{confidence:.2f}%**")

        st.markdown(f"**Status:** {info['status']}  |  **Severity:** {info['severity']}")
        st.write(info["summary"])

        st.markdown("#### Class Confidence Breakdown")
        for cls_name, p in zip(CLASS_NAMES, probs):
            st.progress(float(p), text=f"{cls_name}: {p * 100:.2f}%")

    if show_gradcam:
        st.markdown("---")
        st.subheader("🔍 Explainable AI — Grad-CAM")
        try:
            jet_heatmap = compute_gradcam(model_input, model, is_mobilenet=is_mobilenet)
            if jet_heatmap is not None:
                overlay = np.clip(jet_heatmap * 0.4 + img_array * 0.6, 0, 255).astype(np.uint8)
                g1, g2 = st.columns(2)
                with g1:
                    st.image(resized_img, caption="Model Input (224×224)", use_container_width=True)
                with g2:
                    st.image(overlay, caption="Grad-CAM Focus Regions", use_container_width=True)
            else:
                st.info("Grad-CAM is not available for this model architecture.")
        except Exception as exc:
            st.warning(f"Could not generate Grad-CAM visualization: {exc}")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🩺 Typical Symptoms")
        for s in info["symptoms"]:
            st.markdown(f"- {s}")
    with c2:
        st.subheader("🛡️ General Prevention & Care Tips")
        for tip in info["prevention"]:
            st.markdown(f"- {tip}")

    st.caption(
        "Disclaimer: AgriGuard AI is an educational decision-support tool. "
        "For critical crop management decisions, consult a certified agronomist."
    )


if __name__ == "__main__":
    main()
