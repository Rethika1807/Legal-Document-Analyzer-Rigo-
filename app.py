from __future__ import annotations

import io
from typing import Optional

import streamlit as st

from src.extractors import extract_text_by_extension
from src.model import GraniteInference, TASK_PROMPTS, InferenceSettings
from src.utils import truncate_text


st.set_page_config(page_title="ClauseWise - Legal Analyzer", layout="wide")
st.title("ClauseWise – AI-Powered Legal Document Analyzer")
st.caption("Using IBM Granite 3.0 2B Instruct")


@st.cache_resource(show_spinner=False)
def get_inference() -> GraniteInference:
    # Read optional HF token from Streamlit secrets or env
    hf_token = None
    try:
        hf_token = st.secrets.get("HF_TOKEN") or st.secrets.get("HUGGINGFACEHUB_API_TOKEN")
    except Exception:
        hf_token = None
    return GraniteInference(token=hf_token)


MAX_INPUT_CHARS = 4000


with st.sidebar:
    st.header("Upload Document")
    uploaded = st.file_uploader("PDF / DOCX / TXT", type=["pdf", "docx", "txt"], accept_multiple_files=False)
    st.markdown("---")
    st.subheader("Generation Settings")
    temperature = st.slider("Temperature", 0.0, 1.5, 0.2, 0.05)
    max_new_tokens = st.slider("Max New Tokens", 64, 1024, 500, 32)
    with st.expander("Advanced"):
        st.caption("If the IBM Granite model is gated, set an HF token.")
        token_input = st.text_input("Hugging Face Token (optional)", type="password")
        if token_input:
            st.session_state["HF_TOKEN"] = token_input


text: Optional[str] = None

if uploaded is not None:
    try:
        file_bytes = io.BytesIO(uploaded.read())
        text = extract_text_by_extension(file_bytes, uploaded.name)
    except Exception as e:
        st.error(f"Failed to read file: {e}")


col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("Extracted Text")
    if text:
        shown = truncate_text(text, MAX_INPUT_CHARS)
        st.text_area("Document text (truncated)", value=shown, height=400)
        if len(text) > MAX_INPUT_CHARS:
            st.info("Input truncated for context. Consider processing by sections for long documents.")
    else:
        st.write("Upload a document to begin.")

with col_right:
    st.subheader("Actions")
    classify = st.button("Classify Document")
    clauses = st.button("Extract Clauses")
    simplify = st.button("Simplify Text")
    ner = st.button("Extract Entities")

    if text and (classify or clauses or simplify or ner):
        settings = InferenceSettings(
            max_input_tokens=3500,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
        )
        infer = get_inference()
        user_input = truncate_text(text, 3800)

        if classify:
            with st.spinner("Classifying document..."):
                output = infer.generate(TASK_PROMPTS["classify"], user_input, settings)
            st.markdown("**Classification**")
            st.write(output)

        if clauses:
            with st.spinner("Extracting clauses..."):
                output = infer.generate(TASK_PROMPTS["clauses"], user_input, settings)
            st.markdown("**Clauses**")
            st.write(output)

        if simplify:
            with st.spinner("Simplifying text..."):
                output = infer.generate(TASK_PROMPTS["simplify"], user_input, settings)
            st.markdown("**Simplified Text**")
            st.write(output)

        if ner:
            with st.spinner("Extracting entities..."):
                output = infer.generate(TASK_PROMPTS["ner"], user_input, settings)
            st.markdown("**Entities**")
            st.write(output)