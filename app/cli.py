"""
Interface de linha de comando do sistema de busca semântica de filmes.

Exemplos:
    # modo interativo (REPL), com Word2Vec + HNSW e LLM via Ollama
    python -m app.cli --embedder word2vec_avg --index hnsw

    # uma pergunta única, sem LLM (resposta por template)
    python -m app.cli --embedder sentence_emb --index brute_force \
        --llm none --question "space station romance"

    # rodar o benchmark de complexidade/desempenho
    python -m app.cli --benchmark
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permite `python app/cli.py` além de `python -m app.cli`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src.pipeline import MovieSearchPipeline  # noqa: E402


def run_benchmark(args: argparse.Namespace) -> None:
    import numpy as np

    from src.benchmark import benchmark_indexes, print_report

    print(f"Construindo embeddings ({args.embedder}) para o benchmark...")
    pipe = MovieSearchPipeline(
        embedder_name=args.embedder,
        index_name="brute_force",  # irrelevante aqui; usamos os vetores direto
        limit=args.limit,
        use_cache=not args.no_cache,
    ).build()

    vectors = pipe._doc_vectors
    # Usa alguns documentos como consultas de teste.
    rng = np.random.default_rng(42)
    n_queries = min(args.queries, len(vectors))
    q_idx = rng.choice(len(vectors), size=n_queries, replace=False)
    queries = vectors[q_idx]

    results = benchmark_indexes(vectors, queries, k=config.TOP_K)
    print_report(results)


def run_query(pipe: MovieSearchPipeline, question: str, show_docs: bool) -> None:
    if show_docs:
        docs = pipe.search(question)
        print("\nSinopses recuperadas (busca semântica):")
        for i, d in enumerate(docs, 1):
            print(f"  {i}. {d.title} ({d.year})  sim={d.score:.3f}")
        print()
    answer = pipe.answer(question)
    print("Resposta:\n" + answer + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Busca semântica de filmes (CMU Corpus + Phi-3).")
    p.add_argument("--embedder", default="word2vec_avg",
                   choices=["word2vec_avg", "sentence_emb"])
    p.add_argument("--index", default="hnsw", choices=["brute_force", "hnsw"])
    p.add_argument("--llm", default=None, choices=["ollama", "transformers", "none"],
                   help="Backend da LLM (padrão: config.LLM_BACKEND).")
    p.add_argument("--limit", type=int, default=None,
                   help="Máximo de filmes a carregar (útil p/ máquinas fracas).")
    p.add_argument("--question", default=None, help="Pergunta única (sem REPL).")
    p.add_argument("--show-docs", action="store_true",
                   help="Mostra as sinopses recuperadas antes da resposta.")
    p.add_argument("--no-cache", action="store_true", help="Ignora o cache de embeddings.")
    p.add_argument("--benchmark", action="store_true", help="Roda o benchmark e sai.")
    p.add_argument("--queries", type=int, default=50, help="Nº de consultas no benchmark.")
    args = p.parse_args()

    if args.benchmark:
        run_benchmark(args)
        return

    print(f"Inicializando pipeline: embedder={args.embedder}, index={args.index}, "
          f"llm={args.llm or config.LLM_BACKEND}")
    pipe = MovieSearchPipeline(
        embedder_name=args.embedder,
        index_name=args.index,
        limit=args.limit,
        llm_backend=args.llm,
        use_cache=not args.no_cache,
    ).build()

    if args.question:
        run_query(pipe, args.question, args.show_docs)
        return

    # REPL interativo.
    print("\nPergunte sobre filmes (ex.: 'a movie about an alien signal from space').")
    print("Digite 'sair' para encerrar.\n")
    while True:
        try:
            q = input("pergunta> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"sair", "exit", "quit"}:
            break
        if not q:
            continue
        run_query(pipe, q, args.show_docs)


if __name__ == "__main__":
    main()
