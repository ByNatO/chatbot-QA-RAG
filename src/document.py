from dataclasses import dataclass
from typing import Dict, Any
import numpy as np

@dataclass
class Document:
    """Représente un document avec son contenu, ses métadonnées et son embedding."""
    content: str
    metadata: Dict[str, Any]
    embedding: np.ndarray = None