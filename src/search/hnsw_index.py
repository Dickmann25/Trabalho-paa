"""
Busca aproximada com HNSW (Hierarchical Navigable Small World).

HNSW constrói um grafo de proximidade em múltiplas camadas. A busca "desce" das
camadas mais esparsas (saltos largos) para as mais densas (ajuste fino),
navegando gulosamente para o vizinho mais próximo.

Complexidades (d = dimensão, N = nº de vetores, M = grau do grafo)
-----------------------------------------------------------------
* build:   O(N · log N · d)   — cada inserção custa ~O(log N · d).
* query:   O(log N · d)       — número de saltos ~logarítmico em N.
* espaço:  O(N · d + N · M)   — vetores + arestas do grafo.

Este é o grande ganho algorítmico do projeto: a consulta cai de O(N·d) (força
bruta) para O(log N · d). Em troca:
  1) a busca é APROXIMADA (recall < 100%, controlado por ``ef``);
  2) há um custo de construção do índice pago uma única vez.

Parâmetros de qualidade:
  * ``M`` e ``ef_construction`` afetam a qualidade/tempo da construção.
  * ``ef`` (busca) troca recall por latência em tempo de consulta.
"""
from __future__ import annotations

import numpy as np

import config
from src.embeddings.base import l2_normalize
from src.search.base import SearchIndex


class HNSWIndex(SearchIndex):
    name = "hnsw"

    def __init__(
        self,
        space: str = config.HNSW_SPACE,
        M: int = config.HNSW_M,
        ef_construction: int = config.HNSW_EF_CONSTRUCTION,
        ef_search: int = config.HNSW_EF_SEARCH,
    ):
        self.space = space
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._index = None
        self._n = 0

    def build(self, vectors: np.ndarray) -> "HNSWIndex":
        import hnswlib  # import tardio

        vectors = l2_normalize(vectors.astype(np.float32))
        n, dim = vectors.shape
        self._n = n

        self._index = hnswlib.Index(space=self.space, dim=dim)
        self._index.init_index(
            max_elements=n,
            ef_construction=self.ef_construction,
            M=self.M,
        )
        # Insere todos os vetores; rótulos = índice da linha.
        self._index.add_items(vectors, np.arange(n))
        self._index.set_ef(self.ef_search)
        return self

    def set_ef(self, ef: int) -> None:
        """Ajusta o parâmetro ``ef`` de busca (recall vs. latência)."""
        self.ef_search = ef
        if self._index is not None:
            self._index.set_ef(ef)

    def query(self, vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self._index is None:
            raise RuntimeError("Chame .build(vectors) antes de .query().")
        q = vector.astype(np.float32).reshape(1, -1)
        q = q / max(float(np.linalg.norm(q)), 1e-9)

        k = min(k, self._n)
        labels, distances = self._index.knn_query(q, k=k)
        # hnswlib com space="cosine" devolve distância = 1 - cos.
        # Convertendo de volta para similaridade de cosseno:
        sims = 1.0 - distances[0]
        return labels[0], sims
