import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="News signal check", page_icon="🧭", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container { max-width: 1180px; padding-top: 2.5rem; }
.hero { padding: 1.5rem 1.75rem; border-radius: 18px; background: linear-gradient(135deg, #172554, #1e3a8a); color: white; margin-bottom: 1rem; }
.hero h1 { margin: 0; font-size: 2.35rem; }
.hero p { margin: .45rem 0 0; color: #dbeafe; }
.result-card { padding: 1rem 1.2rem; border: 1px solid #dbeafe; border-radius: 14px; background: #f8fbff; }
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🧭 News signal check</h1><p>Understand the language patterns behind a model assessment.</p></div>', unsafe_allow_html=True)
st.sidebar.title("News signal check")
st.sidebar.caption("Statistical pattern detection — not a truth machine.")
page = st.sidebar.radio("Navigate", ["Analyze news", "History"], label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption(f"API: {API_URL}")
try:
    health = requests.get(f"{API_URL}/health", timeout=2).json()
    st.sidebar.success("API connected" if health.get("model_loaded") else "API running, model missing")
except requests.RequestException:
    st.sidebar.error("API offline")

if page == "Analyze news":
    st.subheader("Analyze an article")
    st.caption("Paste article text and review the model’s language-pattern assessment.")
    examples = {
        "Choose an example": "",
        "Public transport update": "The city council approved a new public transportation plan on Tuesday. The project will add electric buses, improve bus stops, and reduce waiting times for passengers over the next two years.",
        "Health program announcement": "Researchers at the public university announced that their new community health program will provide free medical screenings and educational workshops for residents throughout the summer.",
        "Sensational claim": "Scientists secretly confirmed that drinking a special liquid completely eliminates the need for sleep, but powerful companies are hiding the discovery from the public to protect their profits.",
    }
    example = st.selectbox("Try a sample", list(examples))
    if example != "Choose an example":
        st.session_state["article_text"] = examples[example]
    text = st.text_area("Article text", height=260, key="article_text", placeholder="Paste at least 20 characters…")
    headline = st.text_input("Headline", placeholder="Optional headline", key="headline")
    st.caption(f"{len(text.strip())} characters · minimum 20")
else:
    text, headline = "", ""

if page == "Analyze news" and st.button("Analyze article", type="primary", disabled=len(text.strip()) < 20, use_container_width=True):
    try:
        with st.spinner("Assessing language patterns…"):
            response = requests.post(f"{API_URL}/predict", json={"text": text, "headline": headline or None, "explain": True}, timeout=15)
        response.raise_for_status()
        result = response.json()
        st.divider()
        st.subheader("Model assessment")
        left, right = st.columns([1, 1])
        with left:
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.metric("Assessment", result["label"].replace("_", " ").title())
            st.caption(f"Confidence: {result['confidence']:.1%}")
            st.markdown('</div>', unsafe_allow_html=True)
        with right:
            st.markdown("**Class probabilities**")
            reliable = float(result["probabilities"].get("reliable", 0))
            fake = float(result["probabilities"].get("fake", 0))
            st.progress(reliable, text=f"Reliable · {reliable:.1%}")
            st.progress(fake, text=f"Fake · {fake:.1%}")
        st.caption(result["disclaimer"])
        st.subheader("Influential patterns")
        if result["explanation"]:
            st.dataframe(result["explanation"], use_container_width=True, hide_index=True)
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

