"""
Benchmark das técnicas de busca — o núcleo "PAA" do projeto.

Compara, para cada combinação (embedding × índice):
  * tempo de construção do índice (build);
  * latência média por consulta (query);
  * uso de memória dos vetores;
  * recall@k do HNSW medido contra a força bruta (que é exata).

Também imprime a complexidade teórica de cada método, para confrontar teoria
(Big-O) com a medição empírica — exatamente o que a disciplina pede nos itens
6, 7, 8, 10, 11 e 12 da apresentação.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

import config
from src.search.brute_force import BruteForceIndex
from src.search.hnsw_index import HNSWIndex

# Complexidade teórica de cada método (para exibir no relatório).
COMPLEXITY = {
    "brute_force": {
        "build": "O(N·d)",
        "query": "O(N·d)",
        "space": "O(N·d)",
        "exact": True,
    },
    "hnsw": {
        "build": "O(N·log N·d)",
        "query": "O(log N·d)",
        "space": "O(N·d + N·M)",
        "exact": False,
    },
}


@dataclass
class BenchResult:
    method: str
    n_docs: int
    dim: int
    build_time_s: float
    avg_query_ms: float
    memory_mb: float
    recall_at_k: float | None  # None para o método exato (referência)


def _ground_truth(vectors: np.ndarray, queries: np.ndarray, k: int) -> list[set[int]]:
    """Top-k exato (força bruta) para cada query — referência de recall."""
    bf = BruteForceIndex().build(vectors)
    truth = []
    for q in queries:
        idx, _ = bf.query(q, k=k)
        truth.append(set(int(i) for i in idx))
    return truth


def _recall_at_k(pred: list[set[int]], truth: list[set[int]], k: int) -> float:
    """Fração média de vizinhos verdadeiros recuperados."""
    hits = sum(len(p & t) for p, t in zip(pred, truth))
    return hits / (len(truth) * k)


def benchmark_indexes(
    vectors: np.ndarray,
    queries: np.ndarray,
    k: int = config.TOP_K,
    ef_values: list[int] | None = None,
) -> list[BenchResult]:
    """
    Roda o benchmark de Brute-Force vs. HNSW (com diferentes ``ef``).

    Args:
        vectors: matriz ``(N, d)`` dos documentos (L2-normalizada).
        queries: matriz ``(Q, d)`` de vetores de consulta.
        k: nº de vizinhos.
        ef_values: valores de ``ef`` de busca a testar no HNSW.
    """
    ef_values = ef_values or [16, 32, 64, 128]
    n, dim = vectors.shape
    memory_mb = vectors.nbytes / (1024 * 1024)

    results: list[BenchResult] = []
    truth = _ground_truth(vectors, queries, k)

    # ---- Força bruta (exata) --------------------------------------------- #
    t0 = time.perf_counter()
    bf = BruteForceIndex().build(vectors)
    build_bf = time.perf_counter() - t0

    t0 = time.perf_counter()
    for q in queries:
        bf.query(q, k=k)
    q_bf = (time.perf_counter() - t0) / len(queries) * 1000

    results.append(
        BenchResult("brute_force", n, dim, build_bf, q_bf, memory_mb, recall_at_k=None)
    )

    # ---- HNSW (aproximado) com vários ef --------------------------------- #
    for ef in ef_values:
        t0 = time.perf_counter()
        idx = HNSWIndex(ef_search=ef).build(vectors)
        build_h = time.perf_counter() - t0

        pred = []
        t0 = time.perf_counter()
        for q in queries:
            ids, _ = idx.query(q, k=k)
            pred.append(set(int(i) for i in ids))
        q_h = (time.perf_counter() - t0) / len(queries) * 1000

        recall = _recall_at_k(pred, truth, k)
        results.append(
            BenchResult(f"hnsw(ef={ef})", n, dim, build_h, q_h, memory_mb, recall)
        )

    return results


def print_report(results: list[BenchResult]) -> None:
    """Imprime uma tabela legível com os resultados do benchmark."""
    print("\n" + "=" * 78)
    print(f"{'Método':<16}{'N':>8}{'d':>6}{'build(s)':>11}"
          f"{'query(ms)':>12}{'mem(MB)':>10}{'recall@k':>11}")
    print("-" * 78)
    for r in results:
        recall = "exato" if r.recall_at_k is None else f"{r.recall_at_k:.3f}"
        print(f"{r.method:<16}{r.n_docs:>8}{r.dim:>6}{r.build_time_s:>11.4f}"
              f"{r.avg_query_ms:>12.4f}{r.memory_mb:>10.2f}{recall:>11}")
    print("=" * 78)

    print("\nComplexidade teórica:")
    for name, c in COMPLEXITY.items():
        print(f"  {name:<12} build={c['build']:<16} query={c['query']:<14} "
              f"space={c['space']:<16} exato={c['exact']}")
    print()
