import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

class EmbeddingGenerator:
    """Générateur d'embeddings utilisant ModernBERT via sentence-transformers."""
    
    def __init__(self, model_name: str = "modernbert"):
        """
        Args:
            model_name: Nom du modèle (par défaut 'modernbert').
                        Vous pouvez aussi utiliser 'all-MiniLM-L6-v2' pour tester.
        """
        self.model_name = model_name
        try:
            self.model = SentenceTransformer(model_name)
            st.info(f"Modèle d'embedding chargé : {model_name}")
        except Exception as e:
            st.error(f"Erreur de chargement du modèle d'embedding : {e}")
            self.model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        """Génère les embeddings pour une liste de textes."""
        if self.model is None:
            raise RuntimeError("Modèle d'embedding non disponible")
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embeddings.astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        """Génère l'embedding pour un seul texte."""
        return self.encode([text])[0]