"""
Embedding "Word2Vec Average".

Ideia: treina-se um modelo Word2Vec (skip-gram/CBOW) no corpus; o vetor de um
documento é a MÉDIA dos vetores das palavras que ele contém. É a bag-of-embeddings
mais simples — barata e surpreendentemente competitiva como baseline.

Complexidades
-------------
* Treino do Word2Vec:  O(E · T · w · d)
    E = épocas, T = nº total de tokens, w = janela, d = dimensão.
* Codificar um documento de L tokens:  O(L · d)  (somar L vetores de dim d).
* Codificar o corpus inteiro:  O(T · d).

Vantagem: dimensão d pequena (≈200) => vetores leves.
Limitação: ignora ordem das palavras (a média "perde" a sintaxe).
"""
from __future__ import annotations

import numpy as np

import config
from src.embeddings.base import Embedder, l2_normalize


class Word2VecAverageEmbedder(Embedder):
    name = "word2vec_avg"

    def __init__(
        self,
        vector_size: int = config.W2V_VECTOR_SIZE,
        window: int = config.W2V_WINDOW,
        min_count: int = config.W2V_MIN_COUNT,
        epochs: int = config.W2V_EPOCHS,
        workers: int = config.W2V_WORKERS,
    ):
        self.dim = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.workers = workers
        self._model = None  # gensim.models.Word2Vec

    def fit(self, corpus_tokens: list[list[str]]) -> "Word2VecAverageEmbedder":
        # Import tardio: só exige gensim se este embedder for usado.
        from gensim.models import Word2Vec

        # min_count deve escalar com o tamanho do corpus: num corpus grande
        # (42k sinopses) descartar palavras raras remove ruído; num corpus
        # minúsculo (amostra de testes) isso zeraria o vocabulário. Ajustamos.
        n_docs = len(corpus_tokens)
        min_count = self.min_count if n_docs > 1000 else 1
        epochs = self.epochs if n_docs > 1000 else max(self.epochs, 30)

        self._model = Word2Vec(
            sentences=corpus_tokens,
            vector_size=self.dim,
            window=self.window,
            min_count=min_count,
            epochs=epochs,
            workers=self.workers,
            sg=1,  # skip-gram costuma ir melhor com corpora médios
        )
        return self

    def _doc_vector(self, tokens: list[str]) -> np.ndarray:
        """Média dos vetores das palavras conhecidas do documento."""
        kv = self._model.wv
        vecs = [kv[t] for t in tokens if t in kv]
        if not vecs:
            return np.zeros(self.dim, dtype=np.float32)
        return np.mean(vecs, axis=0).astype(np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Chame .fit(corpus_tokens) antes de encode().")
        # Import tardio para evitar dependência circular no topo do módulo.
        from src.preprocessing import tokenize

        matrix = np.vstack([self._doc_vector(tokenize(t)) for t in texts])
        return l2_normalize(matrix)

    def encode_tokens(self, corpus_tokens: list[list[str]]) -> np.ndarray:
        """Versão otimizada quando os tokens já foram calculados."""
        matrix = np.vstack([self._doc_vector(toks) for toks in corpus_tokens])
        return l2_normalize(matrix)
