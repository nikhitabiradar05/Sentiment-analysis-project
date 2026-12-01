import os
import re
import joblib
import numpy as np
import streamlit as st

MODEL_PATH=os.path.join("models","sentiment_model.joblib")

st.set_page_config(page_title="Customer Review Sentiment Analysis",page_icon="📊",layout="centered")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model=load_model()

def neg_mark(text):
    tokens=re.findall(r"\b[\w']+\b|[.!?,;:]", text.lower())
    out=[]; neg=False
    negators={"not","no","never","don't","doesn't","isn't","wasn't","can't","cannot","hardly","neither","nor"}
    for tok in tokens:
        if tok in ".!?,;:":
            out.append(tok); neg=False; continue
        if neg:
            out.append("NEG_"+tok); neg=False
        else:
            out.append(tok)
        if tok in negators: neg=True
    return " ".join(out)

st.title("📊 Customer Review Sentiment Analysis")
st.write("Enter a customer review to classify its overall sentiment.")

review=st.text_area(
    "Customer Review",
    placeholder="Example: The battery life is excellent and the camera quality is amazing.",
    height=160
)

if st.button("Predict Sentiment",type="primary"):
    if not review.strip():
        st.warning("Please enter a review.")
    else:
        model_text=neg_mark(review)
        raw_prediction=model.predict([model_text])[0]
        probabilities=model.predict_proba([model_text])[0]
        classes=model.classes_
        confidence=float(np.max(probabilities))

        # Transparent uncertainty policy: low-confidence predictions are treated
        # as Neutral because the project has only three output classes.
        prediction=raw_prediction
        source="Machine-learning model"
        if confidence < 0.55:
            prediction="Neutral"
            source="Machine-learning model + low-confidence handling"

        if prediction=="Positive":
            st.success("😊 Positive Sentiment")
        elif prediction=="Negative":
            st.error("😞 Negative Sentiment")
        else:
            st.info("😐 Neutral Sentiment")

        st.metric("Model Confidence",f"{confidence*100:.1f}%")
        st.caption(f"Prediction source: {source}")

        st.subheader("Prediction Probabilities")
        st.bar_chart({c:float(p) for c,p in zip(classes,probabilities)})

        if confidence < 0.55:
            st.info("The model is uncertain about this review, so it is reported as Neutral rather than forcing a high-confidence positive/negative label.")

st.divider()
st.caption("NLP pipeline: negation-aware preprocessing → word/character TF-IDF → calibrated Linear SVM")
st.caption("Labels derived from supplied ratings: 1–2 Negative, 3 Neutral, 4–5 Positive")
