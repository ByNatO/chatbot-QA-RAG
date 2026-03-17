from dataclasses import dataclass

@dataclass
class Config:
    ollama_url: str = "http://localhost:11434"
    chat_model: str = "llama3.2:latest"
    # Modèle d'embedding compatible sentence-transformers
    embedding_model: str = "all-MiniLM-L6-v2"
    faiss_index_path: str = "models/faiss_index.pkl"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 3
    category: str = "QA_Cell_Phones_and_Accessories"
    similarity_threshold: float = 0.5

config = Config()