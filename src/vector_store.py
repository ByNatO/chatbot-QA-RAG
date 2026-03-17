import os
import pickle
import faiss
import numpy as np
import streamlit as st
from typing import List, Tuple
from .document import Document

class VectorStoreManager:
    """Gère l'index FAISS et les documents."""

    def __init__(self, embedding_generator, config):
        self.embedding_generator = embedding_generator
        self.config = config
        self.documents: List[Document] = []
        self.index: faiss.Index = None

    def create_index(self, documents: List[Document]) -> bool:
        """Crée l'index FAISS à partir des documents (doivent déjà avoir leurs embeddings)."""
        if not documents:
            st.error("Aucun document à indexer")
            return False

        # Récupérer tous les embeddings
        embeddings = [doc.embedding for doc in documents if doc.embedding is not None]
        if not embeddings:
            st.error("Aucun embedding disponible")
            return False

        dimension = embeddings[0].shape[0]
        self.index = faiss.IndexFlatL2(dimension)
        embeddings_array = np.array(embeddings).astype('float32')
        self.index.add(embeddings_array)
        self.documents = documents

        st.success(f"Index FAISS créé avec {len(documents)} documents")
        return True

    def save(self):
        """Sauvegarde l'index FAISS et les métadonnées des documents."""
        os.makedirs(os.path.dirname(self.config.faiss_index_path), exist_ok=True)

        # Sauvegarder l'index FAISS dans un fichier .faiss
        if self.index:
            faiss_path = self.config.faiss_index_path.replace('.pkl', '.faiss')
            faiss.write_index(self.index, faiss_path)

        # Sauvegarder les documents (sans leurs embeddings pour économiser de l'espace)
        docs_data = [
            {'content': doc.content, 'metadata': doc.metadata}
            for doc in self.documents
        ]
        with open(self.config.faiss_index_path, 'wb') as f:
            pickle.dump(docs_data, f)

        st.success(f"Index sauvegardé dans {self.config.faiss_index_path}")

    def load(self) -> bool:
        """Charge l'index FAISS et les documents."""
        if not os.path.exists(self.config.faiss_index_path):
            return False

        try:
            # Charger les documents
            with open(self.config.faiss_index_path, 'rb') as f:
                docs_data = pickle.load(f)

            self.documents = [
                Document(content=d['content'], metadata=d['metadata'])
                for d in docs_data
            ]

            # Recalculer les embeddings pour tous les documents chargés
            st.info("Recalcul des embeddings pour les documents chargés...")
            texts = [doc.content for doc in self.documents]
            embeddings = self.embedding_generator.encode(texts)
            for i, emb in enumerate(embeddings):
                self.documents[i].embedding = emb

            # Charger l'index FAISS
            faiss_path = self.config.faiss_index_path.replace('.pkl', '.faiss')
            if os.path.exists(faiss_path):
                self.index = faiss.read_index(faiss_path)
                st.success(f"Index FAISS chargé depuis {faiss_path}")
                return True
            else:
                # Si l'index n'existe pas, le recréer
                st.warning("Fichier FAISS introuvable, recréation de l'index...")
                return self.create_index(self.documents)

        except Exception as e:
            st.error(f"Erreur lors du chargement de l'index : {e}")
            return False

    def search(self, query: str, k: int = None) -> List[Tuple[Document, float]]:
        """Recherche les documents similaires à la requête."""
        if not self.index or not self.documents:
            return []

        k = k or self.config.top_k
        query_emb = self.embedding_generator.encode_one(query)
        query_emb = np.array([query_emb]).astype('float32')

        distances, indices = self.index.search(query_emb, k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents):
                doc = self.documents[idx]
                # Convertir distance L2 en score de similarité (1/(1+d))
                score = 1.0 / (1.0 + distances[0][i])
                results.append((doc, score))

        return results