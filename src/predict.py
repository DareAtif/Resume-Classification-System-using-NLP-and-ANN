import pickle
import numpy as np
from tensorflow.keras.models import load_model
from preprocess import clean_resume

# Load saved files
model = load_model(r"D:\resume-classifier-ann\models\resume_classifier_ann.h5r")

tfidf = pickle.load(open(r"D:\resume-classifier-ann\models\tfidf.pkl","rb"))

label_encoder = pickle.load(open(r"D:\resume-classifier-ann\models\label_encoder.pkl","rb"))

def predict_category(resume_text):
    # clean text
    cleaned = clean_resume(resume_text)
    # Convert to vector
    vector = tfidf.transform([cleaned]).toarray()
    #predict
    prediction = model.predict(vector)
    # get category
    category = label_encoder.inverse_transform([np.argmax(prediction)])

    return category [0]

# Test example
if __name__ == "__main__":

    sample_resume = """
    Python Machine Learning Deep Learning Pandas NumPy SQL Data Analysis
    """

    result = predict_category(sample_resume)

    print("Predicted Category:", result)