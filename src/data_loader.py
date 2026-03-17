import json
import streamlit as st
from typing import List, Dict
from .document import Document

class DataLoader:
    """Charge les données depuis un fichier JSON et crée des documents."""

    def __init__(self, filepath: str):
        self.filepath = filepath

    def load_json(self) -> List[Dict]:
        """Charge le fichier JSON."""
        try:
            with open(self.filepath, 'r', encoding='utf-8-sig') as f:
                return json.load(f)
        except Exception as e:
            st.error(f"Erreur de chargement JSON : {e}")
            return []

    def create_documents(self, data: List[Dict]) -> List[Document]:
        """Transforme les données JSON en objets Document."""
        documents = []
        for item in data:
            content_parts = []
            for key in ['product_name', 'category', 'question', 'answer', 'review', 'specifications', 'price', 'rating']:
                if key in item and item[key]:
                    value = item[key]
                    if not isinstance(value, str):
                        value = str(value)
                    content_parts.append(f"{key}: {value}")

            content = "\n".join(content_parts)

            metadata = {
                'product_name': item.get('product_name', ''),
                'category': item.get('category', ''),
                'question': item.get('question', ''),
                'rating': item.get('rating', ''),
                'price': item.get('price', ''),
                'source': 'amazon_qa'
            }
            documents.append(Document(content=content, metadata=metadata))

        return documents