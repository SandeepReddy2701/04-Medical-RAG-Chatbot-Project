import os
import google.generativeai as genai

class GeminiClient:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key not found. Set GEMINI_API_KEY environment variable.")
        genai.configure(api_key=self.api_key)

    def embeddings(self, model: str = "models/embedding-001", texts=None):
        if texts is None:
            return []
        if isinstance(texts, str):
            texts = [texts]

        response = genai.embed_content(
            model=model,
            content=texts
        )
        # Google API returns different formats depending on batch
        if "embedding" in response:
            return [response["embedding"]]
        elif "data" in response:
            return [item["embedding"] for item in response["data"]]
        else:
            raise RuntimeError("Unexpected embedding response format from Gemini")
