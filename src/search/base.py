"""
Interface comum para os índices de busca vetorial.

Um índice recebe uma matriz de vetores ``(N, d)`` (``build``) e responde
consultas por vizinhos mais próximos (``query``). Manter a interface uniforme
permite comparar Brute-Force vs. HNSW trocando apenas uma linha.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class SearchIndex(ABC):
    name: str = "base"

    @abstractmethod
    def build(self, vectors: np.ndarray) -> "SearchIndex":
        """Indexa a matriz ``(N, d)``. Assume vetores L2-normalizados."""
        raise NotImplementedError

    @abstractmethod
    def query(self, vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Retorna ``(indices, scores)`` dos ``k`` vizinhos mais próximos.

        ``indices``: índices das linhas na matriz original (shape ``(k,)``).
        ``scores``: similaridade de cosseno correspondente (shape ``(k,)``),
        ordenada do mais similar para o menos similar.
        """
        raise NotImplementedError
