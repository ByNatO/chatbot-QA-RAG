import os
import numpy as np
import faiss
import requests
import re
from typing import List, Tuple, Optional
from requests.exceptions import Timeout, ConnectionError

# Load configuration from environment variables
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:latest")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
TOP_K = int(os.getenv("TOP_K", 5))
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", 120))  # increased to 120 seconds

def get_embedding(text: str) -> np.ndarray:
    """Get embedding vector from Ollama."""
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text},
            timeout=OLLAMA_TIMEOUT
        )
        if response.status_code == 200:
            embedding = response.json().get("embedding")
            if embedding:
                return np.array(embedding, dtype=np.float32)
    except Timeout:
        print("Embedding request timed out")
    except Exception as e:
        print(f"Embedding error: {e}")
    return np.zeros(768, dtype=np.float32)

def split_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks, trying to keep sentences intact."""
    if len(text) <= chunk_size:
        return [text]

    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = ""

    for sent in sentences:
        if len(current_chunk) + len(sent) <= chunk_size:
            current_chunk += (" " + sent if current_chunk else sent)
        else:
            if current_chunk:
                chunks.append(current_chunk)
            # Start new chunk with overlap
            overlap_words = current_chunk.split()[-chunk_overlap//5:]  # rough word count
            current_chunk = " ".join(overlap_words) + " " + sent if overlap_words else sent

    if current_chunk:
        chunks.append(current_chunk)
    return chunks

def create_vector_store(chunks: List[str]) -> Tuple[Optional[faiss.Index], List[str]]:
    """Build FAISS index from text chunks."""
    if not chunks:
        return None, []

    embeddings = []
    valid_chunks = []
    for i, chunk in enumerate(chunks):
        emb = get_embedding(chunk)
        if len(emb) > 0:
            embeddings.append(emb)
            valid_chunks.append(chunk)

    if not embeddings:
        return None, []

    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))
    return index, valid_chunks

def search_similar(query: str, index: faiss.Index, chunks: List[str], k: int = TOP_K) -> List[Tuple[str, float]]:
    """Find the k most similar chunks to the query."""
    if index is None or not chunks:
        return []
    query_emb = get_embedding(query)
    if len(query_emb) == 0:
        return []
    distances, indices = index.search(np.array([query_emb]).astype('float32'), k)
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(chunks):
            sim = 1.0 / (1.0 + distances[0][i])
            results.append((chunks[idx], sim))
    return results

def generate_prompt(query: str, context_chunks: List[Tuple[str, float]]) -> str:
    """Build a prompt with the retrieved chunks."""
    context = "\n\n---\n\n".join([f"[Chunk {i+1} (score {score:.2f})]\n{chunk}" for i, (chunk, score) in enumerate(context_chunks)])
    prompt = f"""You are a helpful assistant. Use the following document excerpts to answer the user's question. If the answer cannot be found in the excerpts, say so politely.

Document excerpts:
{context}

User question: {query}

Instructions:
- Answer in the same language as the question.
- Base your answer only on the provided excerpts.
- Be concise but complete.

Answer:"""
    return prompt

def get_ollama_response(prompt: str) -> Tuple[str, bool]:
    """
    Send prompt to Ollama and return the generated answer.
    Returns (answer, success_flag). If success_flag is False, answer contains error message.
    """
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": CHAT_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.7, "num_predict": 500}
            },
            timeout=OLLAMA_TIMEOUT
        )
        if response.status_code == 200:
            return response.json().get("response", ""), True
        else:
            return f"Ollama error: {response.status_code}", False
    except Timeout:
        return "The request to the language model timed out. Please try again with a shorter question or smaller document.", False
    except ConnectionError:
        return "Cannot connect to Ollama. Make sure it is running.", False
    except Exception as e:
        return f"Connection error: {str(e)}", False