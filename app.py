import streamlit as st
import pickle
model = pickle.load(open("fake_news_model.pkl","rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl","rb"))
st.title("Fake News Detection System")
news = st.text_area("Enter News Article")
if st.button("Predict"):
    if news.strip() == "":
        st.warning("Please enter some news text.")
    else:
        news_vector = vectorizer.transform([news])
        prediction = model.predict(news_vector)[0]
        if hasattr(model, "predict_proba"):
            confidence = max(model.predict_proba(news_vector)[0]) * 100
        else:
            confidence = None
        if prediction == 1:
            st.success("Real News")
        else:
            st.error("Fake News")
        if confidence is not None:
            st.write(f"Confidence: {confidence:.2f}%")