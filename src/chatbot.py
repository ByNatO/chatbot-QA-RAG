import streamlit as st
import requests
from datetime import datetime
from typing import List, Dict, Any
from .config import config
from .embeddings import EmbeddingGenerator
from .vector_store import VectorStoreManager
from .data_loader import DataLoader
from .document import Document

class SimpleRAG:
    """Chatbot RAG avec mémoire conversationnelle."""

    def __init__(self):
        self.config = config
        self.embedding_generator = EmbeddingGenerator(self.config.embedding_model)
        self.vector_store = VectorStoreManager(self.embedding_generator, self.config)
        self.conversation_history = []

    def initialize_from_data(self, data_path: str) -> bool:
        """Initialise le système à partir d'un fichier de données."""
        # Essayer de charger l'index existant
        if self.vector_store.load():
            st.success("Base vectorielle chargée depuis le cache.")
            return True

        # Sinon, créer un nouvel index
        loader = DataLoader(data_path)
        data = loader.load_json()
        if not data:
            st.error("Aucune donnée chargée.")
            return False

        documents = loader.create_documents(data)
        if not documents:
            st.error("Aucun document créé.")
            return False

        # Générer les embeddings
        st.info("Génération des embeddings pour les documents...")
        texts = [doc.content for doc in documents]
        embeddings = self.embedding_generator.encode(texts)
        for i, emb in enumerate(embeddings):
            documents[i].embedding = emb

        # Créer l'index
        if not self.vector_store.create_index(documents):
            return False

        self.vector_store.save()
        return True

    def is_category_relevant(self, query: str) -> bool:
        """Vérifie si la question concerne la catégorie."""
        keywords = keywords = [
    # Salutations
    'bonjour', 'salut', 'hello', 'bonsoir', 'coucou', 'merci', 'svp', 's\'il vous plaît',
    # Termes génériques
    'produit', 'article', 'accessoire', 'téléphone', 'mobile', 'smartphone', 'portable',
    'caractéristique', 'spécification', 'fiche technique', 'détail', 'info', 'information',
    'prix', 'tarif', 'coût', 'combien', 'valeur', 'promotion', 'offre', 'soldes', 'discount',
    'avis', 'note', 'évaluation', 'commentaire', 'témoignage', 'retour',
    'comparatif', 'comparer', 'vs', 'ou', 'meilleur', 'top', 'recommandation',
    'acheter', 'achat', 'commander', 'vente', 'magasin', 'boutique', 'en ligne',
    'livraison', 'expédition', 'délai', 'disponibilité', 'stock', 'rupture', 'précommande',
    'garantie', 'sav', 'service après-vente', 'réparation', 'panne', 'problème',
    # Marques principales
    'iphone', 'apple', 'samsung', 'huawei', 'xiaomi', 'oneplus', 'google', 'pixel',
    'motorola', 'nokia', 'sony', 'lg', 'oppo', 'vivo', 'realme', 'honor', 'asus',
    'blackberry', 'htc', 'lenovo', 'zte', 'alcatel', 'wiko',
    # Modèles (mots-clés génériques)
    'galaxy', 'note', 's', 'a', 'm', 'z', 'iphone', 'pro', 'max', 'ultra', 'lite',
    'pixel', 'mi', 'redmi', 'poco', 'nord', 'find', 'reno', 'xperia', 'g',
    # Accessoires
    'chargeur', 'câble', 'cable', 'adaptateur', 'batterie', 'power bank', 'batterie externe',
    'coque', 'étui', 'housse', 'protecteur', 'film', 'vitre', 'écran', 'protection',
    'support', 'dock', 'station', 'oreillette', 'casque', 'écouteurs', 'airpods', 'buds',
    'enceinte', 'haut-parleur', 'bracelet', 'montre', 'smartwatch', 'tracker', 'gps',
    'selfie', 'télécommande', 'tripode', 'trépied', 'stabilisateur', 'gimbal',
    'carte mémoire', 'sd', 'microsd', 'sim', 'nano sim', 'ejecteur', 'outil',
    'film', 'protection écran', 'verre trempé', 'coque rigide', 'coque silicone',
    # Fonctionnalités et caractéristiques
    'appareil photo', 'caméra', 'zoom', 'flash', 'capteur', 'pixel', 'mégapixel',
    'écran', 'affichage', 'amoled', 'lcd', 'résolution', 'tactile', 'stylet',
    'processeur', 'cpu', 'ram', 'mémoire', 'stockage', 'interne', 'externe',
    'batterie', 'autonomie', 'charge', 'rapide', 'sans fil', 'induction',
    'réseau', '4g', '5g', 'wifi', 'bluetooth', 'nfc', 'gps', 'radio',
    'étanche', 'étanchéité', 'ip', 'résistant', 'eau', 'poussière',
    'sécurité', 'reconnaissance', 'empreinte', 'faciale', 'face id', 'touch id',
    'système', 'os', 'android', 'ios', 'mise à jour',
    # Questions et mots interrogatifs
    'comment', 'quel', 'quelle', 'quels', 'quelles', 'combien', 'pourquoi', 'quand',
    'où', 'est-ce que', 'est-ce', 'que', 'qui', 'quoi', 'puis-je', 'peut-on',
    # Autres
    'mode d\'emploi', 'manuel', 'guide', 'tutoriel', 'aide', 'support',
    'compatible', 'fonctionne', 'marche', 'utiliser', 'brancher', 'connecter'
]
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in keywords)

    def generate_prompt(self, query: str, context_docs: List[Document]) -> str:
        """Construit le prompt pour le LLM."""
        context = "\n\n".join([
            f"Document {i+1}:\n{doc.content[:500]}..."
            for i, doc in enumerate(context_docs)
        ])

        history = ""
        if self.conversation_history:
            history = "Historique de la conversation:\n"
            for msg in self.conversation_history[-5:]:
                role = "Utilisateur" if msg['role'] == 'user' else "Assistant"
                history += f"{role}: {msg['content']}\n"

        prompt = f"""Vous êtes un assistant spécialisé dans les produits Amazon de la catégorie '{self.config.category}'.

CONTEXTE (informations sur les produits):
{context}

{history}

QUESTION UTILISATEUR: {query}

INSTRUCTIONS:
1. Si la question ne concerne PAS les téléphones portables ou accessoires mobiles, répondez: "Désolé, je ne peux répondre qu'aux questions concernant les téléphones portables et accessoires mobiles Amazon."

2. Si la question concerne bien cette catégorie:
   - Répondez de manière précise et utile en vous basant sur le contexte
   - Citez les produits pertinents lorsque c'est possible
   - Soyez concis mais complet
   - Proposez des alternatives si plusieurs produits correspondent

3. Si l'utilisateur souhaite acheter, terminez par: "Voulez-vous que je vous aide à acheter ce produit?"

RÉPONSE:"""
        return prompt

    def get_ollama_response(self, prompt: str) -> str:
        """Appelle l'API Ollama pour générer une réponse."""
        try:
            response = requests.post(
                f"{self.config.ollama_url}/api/generate",
                json={
                    "model": self.config.chat_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 500
                    }
                }
            )
            if response.status_code == 200:
                return response.json().get("response", "Pas de réponse")
            else:
                return f"Erreur Ollama: {response.status_code}"
        except Exception as e:
            return f"Erreur de connexion à Ollama: {str(e)}"

    def generate_response(self, query: str) -> Dict[str, Any]:
        """Génère une réponse complète (RAG)."""
        if not self.is_category_relevant(query):
            return {
                "answer": "Désolé, je ne peux répondre qu'aux questions concernant les téléphones portables et accessoires mobiles Amazon.",
                "sources": [],
                "purchase_trigger": False
            }

        # Recherche
        similar_docs = self.vector_store.search(query, k=self.config.top_k)
        context_docs = [doc for doc, score in similar_docs if score > self.config.similarity_threshold]
        sources = []
        for doc, score in similar_docs:
            if score > self.config.similarity_threshold:
                sources.append({
                    "product": doc.metadata.get("product_name", "Produit inconnu"),
                    "category": doc.metadata.get("category", ""),
                    "content": doc.content[:200] + "...",
                    "score": float(score)
                })

        # Génération
        prompt = self.generate_prompt(query, context_docs)
        answer = self.get_ollama_response(prompt)

        # Détection d'intention d'achat
        purchase_keywords = ['acheter', 'achat', 'commander', 'prix', 'achete', 'commande']
        purchase_trigger = any(kw in query.lower() for kw in purchase_keywords)

        # Mise à jour historique
        self.conversation_history.append({"role": "user", "content": query, "timestamp": datetime.now()})
        self.conversation_history.append({"role": "assistant", "content": answer, "timestamp": datetime.now()})
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]

        return {
            "answer": answer,
            "sources": sources,
            "purchase_trigger": purchase_trigger
        }

    def clear_history(self):
        self.conversation_history = []