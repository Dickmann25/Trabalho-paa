"""
Busca exata por similaridade de cosseno (força bruta).

Como os vetores são L2-normalizados, cos(q, d) = q · d. A consulta então é um
produto matriz-vetor ``V @ q`` seguido de um top-k.

Complexidades
-------------
* build:   O(N·d)   — apenas guarda/normaliza a matriz.
* query:   O(N·d)   — produto interno com todos os N vetores.
           + O(N) para selecionar o top-k com ``np.argpartition``
             (seleção parcial; evita ordenar tudo, que seria O(N·log N)).
* espaço:  O(N·d).

É o método EXATO: recall = 100%. Serve de "verdade de referência" (ground truth)
para medir o recall aproximado do HNSW. A desvantagem é o custo linear por
consulta — inviável para N muito grande.
"""
from __future__ import annotations

import numpy as np

from src.embeddings.base import l2_normalize
from src.search.base import SearchIndex


class BruteForceIndex(SearchIndex):
    name = "brute_force"

    def __init__(self):
        self._vectors: np.ndarray | None = None

    def build(self, vectors: np.ndarray) -> "BruteForceIndex":
        # Garante normalização (idempotente se já normalizado).
        self._vectors = l2_normalize(vectors.astype(np.float32))
        return self

    def query(self, vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self._vectors is None:
            raise RuntimeError("Chame .build(vectors) antes de .query().")
        q = vector.astype(np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-9)

        # Similaridades com todos os documentos: O(N·d).
        sims = self._vectors @ q                      # shape (N,)

        k = min(k, sims.shape[0])
        # argpartition: top-k não ordenado em O(N); depois ordenamos só os k.
        part = np.argpartition(-sims, k - 1)[:k]      # O(N)
        order = part[np.argsort(-sims[part])]         # O(k·log k)
        return order, sims[order]
