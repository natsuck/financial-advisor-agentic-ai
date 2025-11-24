from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os

class VectorStore:
    def __init__(self, persist_directory=None):
        persist_directory = persist_directory or "./chroma_data"
        os.makedirs(persist_directory, exist_ok=True)

        self.embeddings = OllamaEmbeddings(model="mxbai-embed-large")

        self.store = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embeddings,
        )

    def add_text(self, text: str, metadata: dict | None = None):
        doc = Document(page_content=text, metadata=metadata or {})
        self.store.add_documents([doc])

    def search(self, query: str, k: int = 5):
        return self.store.similarity_search(query, k=k)

    def count(self) -> int:
        try:
            return self.store._collection.count()
        except Exception:
            return 0
