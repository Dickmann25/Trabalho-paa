"""
Pipeline de ponta a ponta: pergunta -> busca semântica -> resposta da LLM.

Fluxo:
    1. Carrega os filmes (data_loader).
    2. Tokeniza as sinopses (preprocessing).
    3. Gera embeddings dos documentos (Word2Vec Average OU Sentence Embeddings).
    4. Constrói o índice de busca (Brute-Force OU HNSW).
    5. Para cada pergunta: codifica a query, recupera top-k, formata com Phi-3.

Os embeddings e o índice são cacheados em disco para não recomputar a cada
execução.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

import config
from src.data_loader import Movie, load_movies
from src.embeddings.base import Embedder
from src.embeddings.sentence_emb import SentenceEmbedder
from src.embeddings.word2vec_avg import Word2VecAverageEmbedder
from src.llm.phi3_formatter import RetrievedDoc, format_answer
from src.preprocessing import tokenize_corpus
from src.search.base import SearchIndex
from src.search.brute_force import BruteForceIndex
from src.search.hnsw_index import HNSWIndex

EMBEDDERS = {
    "word2vec_avg": Word2VecAverageEmbedder,
    "sentence_emb": SentenceEmbedder,
}
INDEXES = {
    "brute_force": BruteForceIndex,
    "hnsw": HNSWIndex,
}


class MovieSearchPipeline:
    def __init__(
        self,
        embedder_name: str = "word2vec_avg",
        index_name: str = "hnsw",
        limit: int | None = None,
        llm_backend: str | None = None,
        use_cache: bool = True,
    ):
        if embedder_name not in EMBEDDERS:
            raise ValueError(f"Embedder inválido: {embedder_name}. Opções: {list(EMBEDDERS)}")
        if index_name not in INDEXES:
            raise ValueError(f"Índice inválido: {index_name}. Opções: {list(INDEXES)}")

        self.embedder_name = embedder_name
        self.index_name = index_name
        self.limit = limit
        self.llm_backend = llm_backend
        self.use_cache = use_cache

        self.movies: list[Movie] = []
        self.embedder: Embedder | None = None
        self.index: SearchIndex | None = None
        self._doc_vectors: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    # Construção
    # ------------------------------------------------------------------ #
    def _cache_path(self) -> Path:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tag = f"{self.embedder_name}_{self.limit or 'all'}"
        return config.CACHE_DIR / f"embeddings_{tag}.pkl"

    def build(self, verbose: bool = True) -> "MovieSearchPipeline":
        t0 = time.perf_counter()
        self.movies = load_movies(limit=self.limit)
        if verbose:
            print(f"[dados] {len(self.movies)} filmes carregados "
                  f"({time.perf_counter() - t0:.2f}s)")

        cache = self._cache_path()
        if self.use_cache and cache.exists():
            with cache.open("rb") as fh:
                blob = pickle.load(fh)
            self.embedder = blob["embedder"]
            self._doc_vectors = blob["vectors"]
            if verbose:
                print(f"[cache] embeddings carregados de {cache.name}")
        else:
            self._compute_embeddings(verbose)
            if self.use_cache:
                with cache.open("wb") as fh:
                    pickle.dump(
                        {"embedder": self.embedder, "vectors": self._doc_vectors}, fh
                    )

        # Constrói o índice de busca (barato o suficiente para não cachear).
        t1 = time.perf_counter()
        self.index = INDEXES[self.index_name]()
        self.index.build(self._doc_vectors)
        if verbose:
            print(f"[índice] {self.index_name} construído "
                  f"({time.perf_counter() - t1:.2f}s)")
        return self

    def _compute_embeddings(self, verbose: bool) -> None:
        summaries = [m.summary for m in self.movies]

        t0 = time.perf_counter()
        corpus_tokens = tokenize_corpus(summaries)
        if verbose:
            print(f"[pré-proc] tokenização ({time.perf_counter() - t0:.2f}s)")

        t1 = time.perf_counter()
        self.embedder = EMBEDDERS[self.embedder_name]()
        self.embedder.fit(corpus_tokens)
        if verbose:
            print(f"[embedder] {self.embedder_name}.fit "
                  f"({time.perf_counter() - t1:.2f}s)")

        t2 = time.perf_counter()
        if isinstance(self.embedder, Word2VecAverageEmbedder):
            self._doc_vectors = self.embedder.encode_tokens(corpus_tokens)
        else:
            self._doc_vectors = self.embedder.encode(summaries)
        if verbose:
            print(f"[embedder] codificou {len(summaries)} docs "
                  f"({time.perf_counter() - t2:.2f}s)")

    # ------------------------------------------------------------------ #
    # Consulta
    # ------------------------------------------------------------------ #
    def search(self, question: str, k: int = config.TOP_K) -> list[RetrievedDoc]:
        """Recupera os top-k filmes mais relevantes para a pergunta."""
        if self.index is None or self.embedder is None:
            raise RuntimeError("Chame .build() antes de .search().")
        q_vec = self.embedder.encode_one(question)
        indices, scores = self.index.query(q_vec, k=k)
        docs = []
        for idx, score in zip(indices, scores):
            m = self.movies[int(idx)]
            docs.append(
                RetrievedDoc(
                    title=m.title,
                    year=m.year,
                    genres=m.genres,
                    summary=m.summary,
                    score=float(score),
                )
            )
        return docs

    def answer(self, question: str, k: int = config.TOP_K) -> str:
        """Pipeline completo: recupera + formata a resposta com a LLM."""
        docs = self.search(question, k=k)
        return format_answer(question, docs, backend=self.llm_backend)
