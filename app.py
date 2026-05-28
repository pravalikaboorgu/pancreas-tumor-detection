import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# Streamlit config
st.set_page_config(page_title="Pancreatic Tumor Detector", layout="wide")

# Constants
IMG_SIZE = (224, 224)
MODEL_PATH = "resnet50_model.h5"
LAST_CONV_LAYER = "conv5_block3_out"
PREDICTION_THRESHOLD = 0.6

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# Preprocess
def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file).convert('RGB')
    image = image.resize(IMG_SIZE)
    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image, image_array

# Grad-CAM
def make_gradcam_heatmap(img_array, model, last_conv_layer_name=LAST_CONV_LAYER):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# Heatmap overlay
def overlay_heatmap(image, heatmap):
    img = np.array(image)
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
    return overlay

# Bounding box
def draw_bounding_box(image, heatmap, threshold=0.6):
    img = np.array(image)
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    _, binary_map = cv2.threshold(heatmap_resized, threshold, 1, cv2.THRESH_BINARY)
    binary_map = np.uint8(binary_map * 255)

    contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxed_img = img.copy()

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(boxed_img, (x, y), (x + w, y + h), (255, 0, 0), 2)

    return boxed_img

# UI
st.title("🧠 Pancreatic Tumor Detection")
st.markdown("Upload a CT/MRI scan image to detect the presence of tumors and view highlighted regions using Grad-CAM.")

uploaded_file = st.file_uploader("📁 Upload CT/MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image, processed_img = preprocess_image(uploaded_file)
    prediction = model.predict(processed_img)[0][0]

    st.markdown("### 🔍 Prediction Result")

    if prediction > PREDICTION_THRESHOLD:
        heatmap = make_gradcam_heatmap(processed_img, model)
        heatmap_overlay = overlay_heatmap(image, heatmap)
        boxed_image = draw_bounding_box(image, heatmap)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**📷 Original Scan**")
            st.image(image, use_container_width=True)
        with col2:
            st.markdown("**🌡️ Grad-CAM Heatmap**")
            st.image(heatmap_overlay, use_container_width=True)
        with col3:
            st.markdown("**📦 Tumor Region (Boxed)**")
            st.image(boxed_image, use_container_width=True)

        st.success("🚨 Tumor Detected")

    else:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**📷 Uploaded Scan**")
            st.image(image, use_container_width=True)
        with col2:
            st.markdown("**🧠 No Tumor Region Highlighted**")
            st.image(image, use_container_width=True)
        st.success("✅ No Tumor Detected")

    # Explanation
    st.markdown("---")
    st.markdown("### 🧠 How Does Grad-CAM Work?")
    st.markdown("""
    Grad-CAM (Gradient-weighted Class Activation Mapping) helps visualize **where the model focuses** when predicting tumors.

    - **Red/Yellow areas** show strong activation (model suspects tumor)
    - **Blue areas** show less relevance
    - Bounding boxes highlight the suspected region

    This adds explainability to our AI — a key requirement in medical diagnostics.
    """)
