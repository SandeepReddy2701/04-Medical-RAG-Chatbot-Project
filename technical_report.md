# Technical Report

## Overview
This system contains two primary flows:
1. **Document-based RAG**: PDFs ➜ text ➜ chunks ➜ embeddings ➜ Chroma ➜ Retrieval ➜ LLM generation with citations.
2. **AI Doctor Assistant (Multi-Modal)**: Text + (optional) voice + (optional) image captioning.

## Architecture Decisions
- **LangChain** is used for chunking (`RecursiveCharacterTextSplitter`) and RAG chain composition.
- **ChromaDB** for a lightweight local vector store with persistence.
- **Sentence Transformers (all-MiniLM-L6-v2)** as default embeddings (good quality & fast). OpenAI embeddings are supported via env flag.
- **LLM**: By default, the app uses OpenAI if `OPENAI_API_KEY` is present; otherwise, it falls back to a simple local echo model wrapped in a LangChain interface for demo.
- **Image**: Uses `transformers` BLIP captioning pipeline if available; otherwise returns a minimal placeholder analysis.
- **Voice**: Whisper (if installed) or SpeechRecognition + gTTS. Voice is optional.

## Multi-Modal Integration
- The image analysis result is combined with text context; RAG retrieval can be triggered with the user’s text query even when an image is provided.
- Voice ➜ STT ➜ text goes through the same RAG/text flow; response is also generated as TTS mp3 when enabled.

## Safety & Disclaimers
- All outputs include a medical disclaimer banner in the UI.
- Citations are displayed for retrieved chunks to help users verify sources.
- Confidence score is a heuristic based on top-k similarity.

## Performance
- Chunk size defaults to 1000 characters with 200 overlap (token-agnostic for simplicity); adjust in `document_processor.py`.
- Chroma persist directory is `./vectorstore`.

## Future Work
- Add re-ranking (e.g., Cohere or colBERT) and hybrid (BM25 + dense) retrieval.
- Add speciality-specific knowledge bases.
- Add conversation memory storage (SQLite).
