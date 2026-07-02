"""
Interface comum para todos os geradores de embeddings.

Cada embedder recebe textos e devolve uma matriz ``(N, d)`` de vetores densos
em ``float32``. Manter a mesma interface permite trocar Word2Vec por Sentence
Embeddings sem tocar no resto do pipeline (princípio de substituição).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Classe base abstrata para geradores de embeddings."""

    name: str = "base"
    dim: int = 0

    @abstractmethod
    def fit(self, corpus_tokens: list[list[str]]) -> "Embedder":
        """
        Treina/prepara o embedder no corpus (quando aplicável).

        Modelos pré-treinados (Sentence Embeddings) podem apenas retornar
        ``self`` sem treinar nada.
        """
        raise NotImplementedError

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Codifica uma lista de textos numa matriz ``(len(texts), dim)``."""
        raise NotImplementedError

    def encode_one(self, text: str) -> np.ndarray:
        """Codifica um único texto num vetor ``(dim,)``."""
        return self.encode([text])[0]


def l2_normalize(vectors: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """
    Normaliza cada linha para norma L2 = 1.

    Com vetores normalizados, a similaridade de cosseno vira um simples produto
    interno: cos(a, b) = a·b. Isso barateia toda a busca.

    Complexidade: O(N·d).
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, eps)
