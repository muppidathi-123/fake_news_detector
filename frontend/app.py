import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="News signal check", page_icon="🧭", layout="centered")
st.title("News signal check")
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Analyze news", "History"])
st.caption("A learning tool for statistical pattern detection — not a truth machine.")
st.warning("Model assessment is not factual certainty. Always inspect original sources and seek professional fact-checking for important claims.")

if page == "Analyze news":
    text = st.text_area("Paste article text", height=240, placeholder="Paste at least 20 characters…")
    headline = st.text_input("Headline (optional)")
else:
    text, headline = "", ""

if page == "Analyze news" and st.button("Analyze", type="primary", disabled=len(text.strip()) < 20):
    try:
        response = requests.post(f"{API_URL}/predict", json={"text": text, "headline": headline or None, "explain": True}, timeout=15)
        response.raise_for_status()
        result = response.json()
        st.subheader("Model assessment")
        st.metric("Result", result["label"].replace("_", " ").title(), f"{result['confidence']:.1%} confidence")
        st.json(result["probabilities"])
        st.caption(result["disclaimer"])
        st.subheader("Influential patterns")
        st.table(result["explanation"])
        st.subheader("Evidence check")
        st.info("Evidence retrieval is a separate phase and is not available in this MVP.")
    except requests.RequestException as exc:
        st.error(f"Could not reach the API. Start FastAPI first. Details: {exc}")
    except ValueError:
        st.error("The API returned an invalid response. Check the backend logs.")

if page == "History":
    try:
        response = requests.get(f"{API_URL}/history", timeout=10)
        response.raise_for_status()
        items = response.json().get("items", [])
        st.subheader("Previous analyses")
        if items:
            st.dataframe(items, use_container_width=True, hide_index=True)
        else:
            st.info("No analyses have been saved yet.")
    except requests.RequestException as exc:
        st.error(f"Could not reach the API. Start FastAPI first. Details: {exc}")

