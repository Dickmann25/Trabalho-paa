"""
Embedding "Sentence Embeddings".

Usa um modelo Transformer pré-treinado (via ``sentence-transformers``) que já
foi ajustado para produzir vetores em que a similaridade de cosseno reflete
similaridade semântica de frases inteiras. Padrão: ``all-MiniLM-L6-v2`` (384-d).

Complexidades
-------------
* Não há "treino" nosso (o modelo é pré-treinado) => custo de preparação O(1).
* Codificar UM documento de L tokens:  O(L² · h)
    domina o self-attention (h = dimensão interna do modelo). Por isso é bem
    mais caro por documento do que a média de Word2Vec.
* Codificar o corpus:  O(T_docs · L² · h) na pior hipótese, mas na prática usa
    batching e GPU/CPU vetorizada.

Qualidade: normalmente a melhor das duas técnicas de embedding, ao custo de
mais tempo/mais memória.

Observação: este módulo importa ``sentence-transformers`` de forma tardia. Se a
biblioteca (ou o modelo) não estiver disponível, o erro só aparece quando o
embedder é realmente instanciado — o resto do sistema continua funcionando.
"""
from __future__ import annotations

import numpy as np

import config
from src.embeddings.base import Embedder, l2_normalize


class SentenceEmbedder(Embedder):
    name = "sentence_emb"

    def __init__(self, model_name: str = config.SENTENCE_MODEL, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self.dim = 0

    def fit(self, corpus_tokens: list[list[str]] | None = None) -> "SentenceEmbedder":
        """Carrega o modelo pré-treinado. Não usa ``corpus_tokens``."""
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)
        self.dim = self._model.get_sentence_embedding_dimension()
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            self.fit()
        emb = self._model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        return l2_normalize(emb)
