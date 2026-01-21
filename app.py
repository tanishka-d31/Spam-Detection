import streamlit as st
import pickle
import string
import nltk
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from textblob import TextBlob
from wordcloud import WordCloud

nltk.download('punkt')

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    y = [i for i in text if i.isalnum()]
    text = [i for i in y if i not in stopwords.words('english') and i not in string.punctuation]
    text = [ps.stem(i) for i in text]
    return " ".join(text)

tfidf = pickle.load(open("vectorizer.pkl", "rb"))
model = pickle.load(open('model.pkl', 'rb'))

st.title("Email/SMS Spam Classifier")

col1, col2 = st.columns([3, 1])
with col1:
    input_sms = st.text_input("Enter the message", "")

st.write("Try entering a sample message: 'Congratulations! You have won a $500 gift card. Click here to claim!'")

if st.button('Predict'):
    if not input_sms:
        st.warning("Please enter a message before predicting.")
    else:
        with st.spinner('Classifying...'):
            transformed_sms = transform_text(input_sms)
            vector_input = tfidf.transform([transformed_sms])
            result = model.predict(vector_input)[0]
            result_proba = model.predict_proba(vector_input)[0][1]

            st.write(f"Confidence: {result_proba * 100:.2f}%")
            st.header("Spam" if result == 1 else "No Spam")

            fig, ax = plt.subplots(figsize=(5, 3))
            ax.bar(["Not Spam", "Spam"], [1 - result_proba, result_proba])
            st.pyplot(fig)

        sentiment = TextBlob(input_sms).sentiment.polarity
        st.write("Sentiment: ", "Positive" if sentiment > 0 else "Negative" if sentiment < 0 else "Neutral")

        if 'history' not in st.session_state:
            st.session_state.history = []

        st.session_state.history.append(f"{'Spam' if result == 1 else 'Not Spam'}: {input_sms}")

        st.sidebar.header('Prediction History')
        for message in st.session_state.history[-5:]:
            st.sidebar.write(message)

if st.button('Clear History'):
    if 'history' in st.session_state:
        del st.session_state.history
    st.sidebar.write("History cleared!")
