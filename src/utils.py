import os
import streamlit as st

def ensure_dirs():
    os.makedirs("data/medical_documents", exist_ok=True)
    os.makedirs("data/samples", exist_ok=True)
    os.makedirs("vectorstore", exist_ok=True)

def disclaimer_banner():
    st.info("")

def get_embedding_backend_name():
    return os.getenv("EMBEDDINGS_BACKEND", "sentence-transformers").lower()
