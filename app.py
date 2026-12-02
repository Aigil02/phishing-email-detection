from pathlib import Path
import joblib
import streamlit as st
from train_model import extract_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "phishing_model.joblib"

st.set_page_config(page_title="Phishing Email Detector", page_icon="🛡️", layout="centered")
st.title("🛡️ Phishing Email Detection")
st.write("Paste an email message below. The trained model will estimate whether it looks like phishing or safe.")
st.warning("Educational demonstration only. Do not rely on this model as the only security check.")

if not MODEL_PATH.exists():
    st.error("Model not found. First run: python train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)
email_text = st.text_area("Email subject/body", height=220, placeholder="Paste the email text here...")
if st.button("Analyze Email", type="primary"):
    if not email_text.strip():
        st.info("Please paste an email before analyzing.")
    else:
        prediction = model.predict([email_text])[0]
        probabilities = model.predict_proba([email_text])[0]
        classes = list(model.classes_)
        confidence = float(probabilities[classes.index(prediction)])
        features = extract_features(email_text)
        if prediction == "Phishing":
            st.error(f"⚠️ Prediction: {prediction}")
        else:
            st.success(f"✅ Prediction: {prediction}")
        st.metric("Model confidence", f"{confidence:.1%}")
        st.subheader("Extracted email features")
        st.json(features)
        st.caption("A 'Safe' result does not guarantee that an email is genuine. Verify suspicious requests through an official channel.")
