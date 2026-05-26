import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification

# Load model
model = BertForSequenceClassification.from_pretrained("./model")
tokenizer = BertTokenizer.from_pretrained("./model")

model.eval()

# Predict function
def predict_news(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.nn.functional.softmax(outputs.logits, dim=1)

    fake_prob = probs[0][0].item()
    real_prob = probs[0][1].item()

    prediction = torch.argmax(probs).item()

    return prediction, fake_prob, real_prob

# UI
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection System")
st.write("AI-powered fake news classifier using BERT")

news = st.text_area(
    "Paste News Article",
    height=250
)

if st.button("Analyze News"):

    if news.strip() == "":
        st.warning("Please enter some news text.")
    else:

        prediction, fake_prob, real_prob = predict_news(news)

        if prediction == 1:
            st.success("✅ This looks like REAL news")
            st.write(f"Confidence: {real_prob*100:.2f}%")
        else:
            st.error("❌ This looks like FAKE news")
            st.write(f"Confidence: {fake_prob*100:.2f}%")

        st.progress(float(max(fake_prob, real_prob)))