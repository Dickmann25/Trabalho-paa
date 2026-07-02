"""
Benchmark de ESCALA: mostra empiricamente como a latência por consulta cresce
com N para força bruta (∼O(N)) versus HNSW (∼O(log N)).

Usa vetores aleatórios (não precisa do corpus real) para varrer vários N e
medir tempo de construção, latência de consulta e recall@k do HNSW. Os números
gerados aqui alimentam diretamente os itens 6–12 da apresentação
(complexidades, tempo por fase, efeito do índice na qualidade).

Uso:
    python scripts/scaling_benchmark.py
    python scripts/scaling_benchmark.py --sizes 1000 10000 100000 --dim 384
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmark import benchmark_indexes, print_report  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+",
                   default=[1000, 5000, 20000, 50000, 100000])
    p.add_argument("--dim", type=int, default=200)
    p.add_argument("--queries", type=int, default=100)
    p.add_argument("--k", type=int, default=5)
    args = p.parse_args()

    rng = np.random.default_rng(123)
    for n in args.sizes:
        print(f"\n########## N = {n}  (d = {args.dim}) ##########")
        vectors = rng.normal(size=(n, args.dim)).astype(np.float32)
        q_idx = rng.choice(n, size=min(args.queries, n), replace=False)
        queries = vectors[q_idx]
        results = benchmark_indexes(vectors, queries, k=args.k, ef_values=[64])
        print_report(results)


if __name__ == "__main__":
    main()
