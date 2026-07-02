.PHONY: help install sample data test bench run clean

help:
	@echo "Alvos disponíveis:"
	@echo "  make install   - instala as dependências (requirements.txt)"
	@echo "  make sample    - gera a amostra sintética p/ testes offline"
	@echo "  make data      - baixa o CMU Movie Summary Corpus real"
	@echo "  make test      - roda a suíte de testes (pytest)"
	@echo "  make bench     - roda o benchmark de busca (brute-force vs HNSW)"
	@echo "  make run       - abre o REPL interativo (Word2Vec + HNSW)"
	@echo "  make clean     - remove caches e amostras geradas"

install:
	pip install -r requirements.txt

sample:
	python scripts/make_sample_data.py

data:
	python scripts/download_data.py

test:
	pytest -q

bench:
	python -m app.cli --benchmark --embedder word2vec_avg

run:
	python -m app.cli --embedder word2vec_avg --index hnsw

clean:
	rm -rf data/cache __pycache__ */__pycache__ */*/__pycache__ .pytest_cache
