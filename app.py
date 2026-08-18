import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 AI Plant Disease Detection System")
st.write("Upload a plant leaf image to detect the disease.")

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("best_model_stage2.keras")
    return model

model = load_model()

# -----------------------------
# Class Names
# -----------------------------
class_names = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Blueberry___healthy',
    'Cherry_(including_sour)___Powdery_mildew',
    'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)',
    'Peach___Bacterial_spot',
    'Peach___healthy',
    'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Raspberry___healthy',
    'Soybean___healthy',
    'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch',
    'Strawberry___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# -----------------------------
# Upload Image
# -----------------------------
uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    # Preprocess image
    image = image.resize((224, 224))
    image = np.array(image, dtype=np.float32)

    # EXACT preprocessing used during training
    image = preprocess_input(image)

    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)

    # Prediction
    prediction = model.predict(image, verbose=0)

    print("=" * 60)
    print("Prediction vector:")
    print(prediction[0])

    print("Top index:", np.argmax(prediction))
    print("Top confidence:", np.max(prediction))

    top5 = np.argsort(prediction[0])[-5:][::-1]

    for i in top5:
        print(i, class_names[i], prediction[0][i])

    print("=" * 60)

    predicted_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    disease = class_names[predicted_index]

    display_name = disease.replace("___", " : ").replace("_", " ")

    st.success(f"Prediction : {disease}")
    st.info(f"Confidence : {confidence:.2f}%")
    # Read remedies database
    remedies = pd.read_csv("remedies.csv")

    # Get matching disease
    result = remedies[remedies["disease"] == disease]

    if not result.empty:

        plant = result.iloc[0]["plant"]
        remedy = result.iloc[0]["remedy"]
        prevention = result.iloc[0]["prevention"]

        st.markdown("---")

        st.subheader("🌱 Plant")
        st.write(plant)

        st.subheader("🦠 Disease")
        st.write(disease)

        st.subheader("💊 Remedy")
        st.write(remedy)

        st.subheader("🛡️ Prevention")
        st.write(prevention)

    else:
        st.error("No remedy found.")

    