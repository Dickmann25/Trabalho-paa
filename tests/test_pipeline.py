"""
Testes do pipeline usando a amostra sintética.

Rode com:  pytest -q
(Requer ter rodado antes: python scripts/make_sample_data.py)

Estes testes cobrem as partes que NÃO exigem download de modelos pesados:
pré-processamento, Word2Vec Average, força bruta e HNSW.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from src.preprocessing import tokenize  # noqa: E402
from src.search.brute_force import BruteForceIndex  # noqa: E402
from src.search.hnsw_index import HNSWIndex  # noqa: E402


def test_tokenize_removes_stopwords_and_punct():
    toks = tokenize("The quick, brown fox! Running over the LAZY dog.")
    assert "the" not in toks           # stopword removida
    assert "quick" in toks
    assert "lazy" in toks              # lowercase
    assert all(t.isalpha() for t in toks)


def test_brute_force_finds_exact_neighbor():
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(100, 32)).astype(np.float32)
    idx = BruteForceIndex().build(vecs)
    # A consulta é o próprio vetor 7 -> deve retornar 7 como top-1.
    ids, sims = idx.query(vecs[7], k=3)
    assert ids[0] == 7
    assert sims[0] == pytest.approx(1.0, abs=1e-5)


def test_hnsw_matches_brute_force_on_easy_data():
    rng = np.random.default_rng(1)
    vecs = rng.normal(size=(500, 64)).astype(np.float32)
    bf = BruteForceIndex().build(vecs)
    hn = HNSWIndex(ef_search=128).build(vecs)

    # Em dados fáceis, o top-1 do HNSW deve bater com o exato na maioria.
    matches = 0
    for i in range(50):
        q = vecs[i]
        bf_ids, _ = bf.query(q, k=1)
        hn_ids, _ = hn.query(q, k=1)
        matches += int(bf_ids[0] == hn_ids[0])
    assert matches >= 48  # recall@1 alto esperado


@pytest.mark.skipif(
    not config.PLOT_SUMMARIES_FILE.exists(),
    reason="Amostra ausente; rode scripts/make_sample_data.py",
)
def test_pipeline_end_to_end_template():
    from src.pipeline import MovieSearchPipeline

    pipe = MovieSearchPipeline(
        embedder_name="word2vec_avg",
        index_name="hnsw",
        llm_backend="none",     # sem LLM: usa template, roda offline
        use_cache=False,
    ).build(verbose=False)

    docs = pipe.search("a signal from deep space aliens", k=3)
    assert len(docs) == 3
    # O filme sobre sinal do espaço deve aparecer entre os top-3.
    titles = [d.title for d in docs]
    assert any("Deep Signal" in t for t in titles)

    answer = pipe.answer("a signal from deep space aliens", k=3)
    assert isinstance(answer, str) and len(answer) > 0
