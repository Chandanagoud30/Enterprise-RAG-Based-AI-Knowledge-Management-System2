import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "change-me")
HEADERS = {"X-API-Key": API_KEY}

st.set_page_config(page_title="Enterprise Knowledge AI", page_icon="📚", layout="wide")
st.title("📚 Enterprise RAG Knowledge Assistant")
st.caption("Upload internal knowledge documents and ask questions grounded in their content.")

with st.sidebar:
    st.header("Document library")
    uploaded = st.file_uploader("Upload PDF, DOCX, or TXT files",
                                type=["pdf", "docx", "txt"], accept_multiple_files=True)
    if st.button("Index documents", type="primary", disabled=not uploaded):
        payload = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                   for f in uploaded]
        try:
            response = requests.post(f"{API_URL}/documents/upload", headers=HEADERS,
                                     files=payload, timeout=180)
            response.raise_for_status()
            st.success(response.json())
        except requests.RequestException as exc:
            st.error(f"Upload failed: {exc}")
    st.divider()
    st.subheader("Indexed documents")
    try:
        response = requests.get(f"{API_URL}/documents", headers=HEADERS, timeout=15)
        response.raise_for_status()
        docs = response.json().get("documents", [])
        if docs:
            for name in docs:
                st.write(f"📄 {name}")
        else:
            st.info("No documents indexed yet.")
    except requests.RequestException:
        st.warning("API is unavailable. Start the FastAPI server.")

question = st.text_area("Ask a question about your uploaded documents",
                        placeholder="Example: What is the company's remote work policy?",
                        height=100)
if st.button("Ask AI", type="primary"):
    if len(question.strip()) < 3:
        st.warning("Enter a question with at least 3 characters.")
    else:
        try:
            with st.spinner("Searching documents and preparing an answer..."):
                response = requests.post(f"{API_URL}/chat", headers=HEADERS,
                                         json={"question": question}, timeout=120)
                response.raise_for_status()
                result = response.json()
            st.subheader("Answer")
            st.write(result["answer"])
            st.subheader("Retrieved sources")
            for i, source in enumerate(result["sources"], start=1):
                with st.expander(f"[Source {i}] {source['document']} — chunk {source['chunk']}"):
                    st.write(source["excerpt"])
        except requests.RequestException as exc:
            st.error(f"Could not get an answer: {exc}")
