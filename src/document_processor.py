from typing import List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pypdf import PdfReader
import io

class PDFIngestor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def load_pdf_bytes(self, content_bytes: bytes, source_name: str = "uploaded.pdf"):
        reader = PdfReader(io.BytesIO(content_bytes))
        full_text = []
        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            meta = {"source": source_name, "page": i + 1}
            full_text.append({"text": text, "metadata": meta})
        # Split into chunks with metadata propagation
        docs = []
        for item in full_text:
            chunks = self.splitter.split_text(item["text"])
            for ch in chunks:
                docs.append({"text": ch, "metadata": item["metadata"]})
        return docs
