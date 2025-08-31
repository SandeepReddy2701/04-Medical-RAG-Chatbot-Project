from typing import List, Dict, Any, Callable
import os
#import google.generativeai as genai

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# Optional Gemini import
try:
    from gemini import GeminiClient
except ImportError:
    GeminiClient = None

from src.utils import get_embedding_backend_name

class VectorKnowledgeBase:
    def __init__(self, persist_dir: str = "vectorstore"):
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="medical-kb",
            embedding_function=self._make_embedder()
        )
        self._id_counter = 0

    def _make_embedder(self):
        backend = get_embedding_backend_name()
        
        # Use Gemini embeddings if configured
        if backend == "gemini" and GeminiClient is not None and os.getenv("GEMINI_API_KEY"):
            class GeminiEmbedder:
                def __init__(self):
                    self.client = GeminiClient(api_key=os.getenv("GEMINI_API_KEY"))
                    self.model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embed-001")
                def __call__(self, texts: List[str]) -> List[List[float]]:
                    embeddings = self.client.embeddings.create(model=self.model, input=texts)
                    return [e["embedding"] for e in embeddings["data"]]
            return GeminiEmbedder()

        # Fallback: local sentence-transformers
        else:
            return SentenceTransformerEmbeddingFunction(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

    def add_documents(self, docs: List[Dict[str, Any]]):
        ids, texts, metadatas = [], [], []
        for d in docs:
            self._id_counter += 1
            ids.append(str(self._id_counter))
            texts.append(d["text"])
            metadatas.append(d["metadata"])
        if texts:
            self.collection.add(ids=ids, documents=texts, metadatas=metadatas)

    def get_retriever(self, top_k: int = 3) -> Callable[[str], List[Any]]:
        def retrieve(query: str):
            res = self.collection.query(query_texts=[query], n_results=top_k)
            docs = []
            for i in range(len(res["ids"][0])):
                content = res["documents"][0][i]
                meta = res["metadatas"][0][i] or {}
                docs.append(SimpleDoc(
                    page_content=content,
                    metadata=meta,
                    score=res["distances"][0][i] if "distances" in res else None
                ))
            return docs
        return retrieve

class SimpleDoc:
    def __init__(self, page_content: str, metadata: Dict[str, Any], score=None):
        self.page_content = page_content
        self.metadata = metadata
        self.score = score
