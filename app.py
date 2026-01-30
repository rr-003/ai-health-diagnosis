import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# -------------------------------
# Streamlit Page Config
# -------------------------------
st.set_page_config(page_title="AI Health Diagnosis", layout="wide")
st.title("🧠 AI-Based System for Mental Health & Brain Cancer Diagnosis")
st.markdown("### Analyze mental health from text and detect brain tumors from MRI images using AI")

# -------------------------------
# Caching Model Load
# -------------------------------
@st.cache_resource
def load_mental_model():
    mental_model = pickle.load(open("models/mental_health_model.pkl", "rb"))
    vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))
    return mental_model, vectorizer

@st.cache_resource
def load_brain_model():
    return load_model("models/brain_cancer_model.h5")

mental_model, vectorizer = load_mental_model()
brain_model = load_brain_model()

# -------------------------------
# Sidebar: Diagnosis Selection
# -------------------------------
option = st.sidebar.radio("Select Diagnosis Type:", ["Mental Health", "Brain Cancer"])

# -------------------------------
# Mental Health Section
# -------------------------------
if option == "Mental Health":
    st.subheader("💬 Mental Health Analysis")
    user_input = st.text_area("Enter your thoughts or feelings (1-2 sentences):")

    if st.button("Analyze"):
        if user_input.strip() == "":
            st.warning("Please enter some text for analysis.")
        else:
            # Convert text to numeric features
            text_vector = vectorizer.transform([user_input])
            prediction = mental_model.predict(text_vector)[0]
            st.success(f"Predicted Mental Health Status: **{prediction}**")

# -------------------------------
# Brain Cancer Section
st.subheader("🧬 Brain MRI Tumor Detection")
uploaded_file = st.file_uploader("Upload MRI image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded MRI Image", use_container_width=True)

    if st.button("Predict"):
        img = image.load_img(uploaded_file, target_size=(128, 128))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        result = brain_model.predict(img_array)[0][0]
        label = "Tumor Detected" if result > 0.5 else "No Tumor Detected"
        st.success(f"Prediction: **{label}**")

