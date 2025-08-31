# 🏥 Advanced Medical RAG Chatbot

An **intelligent multi-modal medical assistant** powered by **Retrieval Augmented Generation (RAG)**. This project processes medical documents, speech, and images to return **contextually relevant, safe, and explainable** answers.

⚠️ **Disclaimer:** This system is for **educational purposes only**. It must not be used for real medical decisions.

---

## 📌 Problem Statement

Medical knowledge is often locked in PDFs, research papers, and imaging data. Patients and professionals need **fast, contextual access** to this knowledge. This project demonstrates how to:

* Create a **knowledge base** from medical PDFs.
* Use **vector search** for efficient retrieval.
* Integrate **LLMs (Gemini)** for contextual reasoning.
* Support **multi-modal interactions** (text, voice, image).

---

## 🎯 Learning Objectives

* ✅ Build a complete RAG pipeline (document ingestion → embeddings → retrieval → LLM).
* ✅ Work with vector stores (ChromaDB) and hybrid embedding backends (Gemini / SentenceTransformers).
* ✅ Integrate voice support (STT + TTS).
* ✅ Plan vision-language model integration for medical image analysis.
* ✅ Build an interactive app with Streamlit.
* ✅ Enforce safe prompting with disclaimers.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U[User Query] -->|Text/Voice/Image| IN[Input Layer]
    IN --> DOC[PDF Ingestor]
    DOC --> VDB[ChromaDB Vector Store]
    IN --> RET[Retriever]
    VDB --> RET
    RET --> PROMPT[System Prompt + Context Formatting]
    PROMPT --> LLM[Gemini LLM]
    LLM --> OUT[Answer Generator]
    OUT -->|Text/Voice/Image| U
```

* **Document Ingestion** → Extracts and chunks PDFs.
* **Vector Storage** → Stores embeddings with metadata in ChromaDB.
* **Prompt Engineering** → Governs safety and style of responses.
* **RAG Pipeline** → Retrieves relevant chunks and generates responses.
* **Voice Layer** → STT (SpeechRecognition) + TTS (gTTS).
* **UI Layer** → Streamlit app for text, voice, and image queries.

---

## 📂 Project Structure

```
medical-rag-chatbot/
├── src/
│   ├── pdf_ingestor.py       # PDF loading & chunking
│   ├── gemini.py             # Gemini embeddings client
│   ├── vector_store.py       # ChromaDB with embeddings
│   ├── rag_pipeline.py       # RAG orchestration
│   ├── prompts.py            # System safety prompts
│   ├── voice.py              # STT + TTS integration
│   └── utils.py              # Helper functions
├── data/
│   ├── medical_documents/    # PDFs for knowledge base
│   └── samples/              # Example files
├── vectorstore/              # Persistent Chroma index
├── app.py                    # Streamlit interface
├── requirements.txt
└── README.md
```

---

## 🔍 Core Features

### Document-Based RAG

* PDF ingestion & recursive text chunking (500 tokens, 20 overlap).
* Embeddings via **Gemini** or **SentenceTransformers**.
* Retrieval with **semantic similarity search**.
* Context-aware answers with **citations + confidence scores**.

### Voice Integration

* **Speech-to-Text (STT):** Converts spoken queries to text.
* **Text-to-Speech (TTS):** Reads AI responses aloud.
* Supports real-time voice queries and playback.

### Image Analysis (Planned)

* Upload medical images (X-ray, MRI, skin photos, DICOM).
* Analyze with GPT-4V, LLaVA, or BLIP-2.
* Combine text + image for comprehensive reports.

### Streamlit Interface

* Tabs for **Text Q\&A**, **Voice**, **Image**, and **Multi-Modal** queries.
* Upload PDFs and manage knowledge base.
* Display answers with **sources + disclaimers**.

---

## 📊 Sample Test Cases

**Text Query**

```json
{
  "answer": "Diabetes symptoms include frequent urination, excessive thirst... Disclaimer: This is not medical advice.",
  "sources": ["Medical_Book_Chapter_5_Page_123", "Medical_Book_Chapter_8_Page_89"],
  "confidence_score": 0.87,
  "response_type": "text"
}
```

**Voice Query**

* Input: spoken question *“What should I do for a headache?”*
* Output: transcription → RAG answer → spoken TTS reply.

**Image Query (Planned)**

* Input: skin rash + question.
* Output: observations + recommendations + disclaimer.

---

## 📦 Tech Stack

* **LLMs & Embeddings:** Google Gemini, SentenceTransformers
* **Vector DB:** ChromaDB (persistent)
* **Orchestration:** LangChain/LangGraph
* **Speech:** SpeechRecognition, gTTS, PyDub
* **Documents:** PyPDF
* **Interface:** Streamlit

---

## ⚙️ Setup

```bash
# 1. Create environment
conda create -n medical-rag python=3.11
conda activate medical-rag

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Streamlit app
streamlit run app.py
```

Create `.env` file:

```ini
GEMINI_API_KEY=your_key_here
EMBEDDINGS_BACKEND=sentence-transformers   # or "gemini"
```

---

## 🔮 Future Improvements

* Specialty-specific AI doctors (cardiology, dermatology, radiology).
* Clinical decision support (symptom checker, treatment suggestions).
* Advanced retrieval (re-ranking, cross-modal similarity).
* Multi-language support.
* Enhanced UI (dark mode, mobile, exportable reports).

---
