import pandas as pd
import pickle

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidataVectorizer
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

from preprocess import clean_resume


# Load dataset
data = pd.read_csv("../data/UpdatedResumeDataSet.csv")

# Clean text
data['Cleaned'] = data['Resume'].apply(clean_resume)

# Encode labels
encoder = LabelEncoder()

y = encoder.fit_transform(data['Category'])

# TF-Idata
tfidf = TfidataVectorizer(max_features=5000)

X = tfidf.fit_transform(data['Cleaned']).toarray()

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build model
model = Sequential()

model.add(Dense(512, activation='relu', input_shape=(5000,)))
model.add(Dropout(0.3))

model.add(Dense(256, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(128, activation='relu'))

model.add(Dense(len(encoder.classes_), activation='softmax'))

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(X_train, y_train, epochs=15, batch_size=32)

# Save model
model.save("D:\resume-classifier-ann\models\resume_classifier_ann.h5")

pickle.dump(tfidf, open("D:\resume-classifier-ann\models\tfidf.pkl", "wb"))

pickle.dump(label_encoder, open("D:\resume-classifier-ann\models\label_encoder.pkl", "wb"))

print("Training completed and model saved.")
