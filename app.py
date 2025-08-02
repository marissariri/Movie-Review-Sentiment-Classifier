# app.py
import streamlit as st
import re
import joblib
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Load model components
model = joblib.load("/Users/marissarahmania/data_science/NLP/model.pkl")
vectorizer = joblib.load("/Users/marissarahmania/data_science/NLP/vectorizer.pkl")
le = joblib.load("/Users/marissarahmania/data_science/NLP/label_encoder.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)  # remove HTML tags
    text = re.sub(r"[^\w\s]", "", text)  # remove punctuation
    text = re.sub(r"\d+", "", text)  # remove numbers
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

st.title("🎬 IMDB Sentiment Classifier")

user_input = st.text_area("Enter a movie review:")
if st.button("Analyze"):
    cleaned = clean_text(user_input)
    vec = vectorizer.transform([cleaned])
    result = model.predict(vec)
    sentiment = le.inverse_transform(result)[0]
    st.write("Predicted Sentiment:", sentiment)
