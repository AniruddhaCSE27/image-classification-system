import os
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

from utils import preprocess_uploaded_image

# ---------------- CONFIG ----------------
st.set_page_config(page_title="AI Image Classifier", layout="centered")

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_trained_model():
    model_path = "model/image_classifier.h5"
    if not os.path.exists(model_path):
        return None
    return load_model(model_path)

model = load_trained_model()

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #020617;
}
.main {
    background: linear-gradient(135deg, #020617, #0f172a);
    color: white;
}
.title {
    font-size: 38px;
    font-weight: 700;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #94a3b8;
    margin-bottom: 30px;
}
.card {
    background: rgba(255,255,255,0.05);
    padding: 25px;
    border-radius: 15px;
    backdrop-filter: blur(10px);
    box-shadow: 0px 10px 30px rgba(0,0,0,0.4);
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<div class="title">🚀 AI Image Classification System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload an image and let AI predict its class</div>', unsafe_allow_html=True)

# ---------------- MAIN ----------------
if model is None:
    st.error("Model not found. Run train.py first.")
else:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("🔍 Analyze Image"):
            with st.spinner("Analyzing..."):
                processed_image = preprocess_uploaded_image(image)
                predictions = model.predict(processed_image, verbose=0)[0]

                predicted_index = int(np.argmax(predictions))
                confidence = float(np.max(predictions))

                st.success(f"🎯 Prediction: {CLASS_NAMES[predicted_index]}")
                st.info(f"Confidence: {confidence:.4f}")

                st.subheader("📊 Class Probabilities")

                for class_name, prob in zip(CLASS_NAMES, predictions):
                    st.write(f"{class_name}: {prob:.4f}")

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("""
<hr>
<center style="color: gray;">
Built by Aniruddha Pathak • AI/ML Project
</center>
""", unsafe_allow_html=True)