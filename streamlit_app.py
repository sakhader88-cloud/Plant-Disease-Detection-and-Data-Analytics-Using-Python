"""Optional demo UI. Run: streamlit run app/streamlit_app.py
Set API_URL to your deployed Cloud Function URL."""
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8080")

st.title("Plant Disease Detector")
file = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"])
if file:
    st.image(file, width=300)
    r = requests.post(API_URL, files={"image": file.getvalue()}, timeout=60)
    if r.ok:
        res = r.json()
        for p in res["predictions"]:
            st.write(f"**{p['label'].replace('___', ' - ').replace('_', ' ')}**: {p['confidence']:.1%}")
        if res.get("low_confidence"):
            st.warning("Low confidence. Try a clearer, closer photo of a single leaf.")
    else:
        st.error(r.text)
