# app.py

import streamlit as st
import google.generativeai as genai
from PIL import Image
import io

# ============ Gemini Setup ============
genai.configure(api_key="AIzaSyCYRNzF4FJr_OOW1waL1NUKr6gh_MIRPFE")
gmodel = genai.GenerativeModel("gemini-2.5-pro", 
                              generation_config={"temperature": 0.4})

# ============ Streamlit UI ============
st.set_page_config(page_title="🧠 MS MRI Analyzer", layout="centered")

st.title("🧠 MS MRI Scan Analyzer")
st.markdown("Upload MRI brain scans. Gemini will analyze and give insights regarding **Multiple Sclerosis**.")

# File uploader
uploaded_files = st.file_uploader("Upload MRI scans (PNG, JPG, or JPEG)", 
                                   type=["png", "jpg", "jpeg"], 
                                   accept_multiple_files=True)

# Optional: User input
clinical_notes = st.text_area("Optional: Add any clinical context or symptoms", placeholder="E.g. Patient history, age, MS type...")

if st.button("Analyze with Gemini"):

    if not uploaded_files:
        st.warning("Please upload at least one MRI scan.")
    else:
        st.info("Analyzing MRI scans with Gemini...")

        images_data = []

        try:
            # Load and prepare image content
            for uploaded_file in uploaded_files:
                image = Image.open(uploaded_file)
                buffered = io.BytesIO()
                image.save(buffered, format="PNG")
                image_bytes = buffered.getvalue()
                images_data.append({
                    "mime_type": "image/png",
                    "data": image_bytes,
                })

            # Prompt for Gemini
            prompt = """
            You are a world-class neurologist and neuroradiologist with deep expertise in Multiple Sclerosis.
            Analyze the following MRI brain scans and provide:
            - Signs of demyelination or lesions typical of MS
            - Probable diagnosis (RRMS, SPMS, PPMS, etc.)
            - Recommendations for follow-up (e.g. additional tests, clinical exams)
            - Any red flags or urgent concerns
            """

            if clinical_notes:
                prompt += f"\n\nPatient context:\n{clinical_notes.strip()}"

            # Send images + prompt
            response = gmodel.generate_content(
                contents=[prompt] + images_data,
                stream=False
            )

            st.success("Analysis complete:")
            st.markdown(response.text)

        except Exception as e:
            st.error(f"Something went wrong during analysis: {e}")




import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
# Load and preprocess data
@st.cache_data
def load_data():
    data = pd.read_csv("data.csv")
    data = data.drop(columns=["Unnamed: 0", "Initial_EDSS", "Final_EDSS"])
    X = data.drop(columns=["group"])
    y = data["group"]
    return train_test_split(X, y, test_size=0.1, random_state=1), X.columns
(train_X, test_X, train_y, test_y), feature_names = load_data()
# Train model
@st.cache_resource
def train_model():
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=1)
    model.fit(train_X, train_y)
    return model
model = train_model()
# Streamlit UI
st.title("Multiple Sclerosis Predictor")
st.markdown("Please answer the following questions to predict your MS status:")
# Map questions to input widgets
user_input = {}
questions_widgets = {
    "Gender": st.selectbox("Your gender", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female"),
    "Age": st.number_input("Your age (years)", min_value=1, max_value=120, value=30),
    "Schooling": st.number_input("Years of schooling", min_value=0, max_value=25, value=12),
    "Breastfeeding": st.selectbox("Breastfed as a child?", [1, 2, 3], format_func=lambda x: {1: "Yes", 2: "No", 3: "Unknown"}[x]),
    "Varicella": st.selectbox("Varicella Status", [1, 2, 3], format_func=lambda x: {1: "Positive", 2: "Negative", 3: "Unknown"}[x]),
    "Initial_Symptom": st.selectbox("Initial Symptom", list(range(1, 16))),
    "Mono_or_Polysymptomatic": st.selectbox("Mono or Polysymptomatic?", [1, 2, 3], format_func=lambda x: {1: "Mono", 2: "Poly", 3: "Unknown"}[x]),
    "Oligoclonal_Bands": st.selectbox("Oligoclonal Bands", [0, 1, 2], format_func=lambda x: {0: "Negative", 1: "Positive", 2: "Unknown"}[x]),
    "LLSSEP": st.selectbox("LLSSEP", [0, 1]),
    "ULSSEP": st.selectbox("ULSSEP", [0, 1]),
    "VEP": st.selectbox("VEP", [0, 1]),
    "BAEP": st.selectbox("BAEP", [0, 1]),
    "Periventricular_MRI": st.selectbox("Periventricular MRI", [0, 1]),
    "Cortical_MRI": st.selectbox("Cortical MRI", [0, 1]),
    "Infratentorial_MRI": st.selectbox("Infratentorial MRI", [0, 1]),
    "Spinal_Cord_MRI": st.selectbox("Spinal Cord MRI", [0, 1]),
}
for feature, widget_value in questions_widgets.items():
    user_input[feature] = widget_value
if st.button("Predict"):
    input_df = pd.DataFrame([user_input])
    prediction = model.predict(input_df)[0]
    if prediction == 1:
        st.success("According to our model, you are **negative** for Multiple Sclerosis.")
    elif prediction == 2:
        st.error("According to our model, you are **positive** for Multiple Sclerosis.")
    else:
        st.warning("Unexpected result.")
