import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))


# Clean function
def clean_resume(text):

    text = str(text)
    text = text.lower()

    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = re.sub(r'\s+', ' ', text).strip()

    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)


# Load model and files
model = load_model("models/resume_classifier_ann.h5")

tfidf = pickle.load(open("models/tfidf.pkl", "rb"))

label_encoder = pickle.load(open("models/label_encoder.pkl", "rb"))


# Streamlit UI
st.title("📄 Resume Classification System")
st.write("AI-powered Resume Category Predictor")


# Text input
resume_text = st.text_area("Paste Resume Text Here")


# Predict button
if st.button("Predict Category"):

    if resume_text != "":

        cleaned = clean_resume(resume_text)

        vector = tfidf.transform([cleaned]).toarray()

        prediction = model.predict(vector)

        category = label_encoder.inverse_transform(
            [np.argmax(prediction)]
        )

        st.success(f"Predicted Category: {category[0]}")

    else:

        st.warning("Please paste resume text")
