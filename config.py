"""
Configuração central do projeto.

Todos os caminhos, hiperparâmetros e nomes de modelo ficam aqui para que os
demais módulos não tenham valores "mágicos" espalhados pelo código.
"""
from pathlib import Path

# --------------------------------------------------------------------------- #
# Caminhos
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
CORPUS_DIR = DATA_DIR / "MovieSummaries"          # onde o corpus da CMU é extraído
CACHE_DIR = DATA_DIR / "cache"                    # embeddings/índices pré-computados

PLOT_SUMMARIES_FILE = CORPUS_DIR / "plot_summaries.txt"
METADATA_FILE = CORPUS_DIR / "movie.metadata.tsv"

# URL oficial do CMU Movie Summary Corpus
CORPUS_URL = "http://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz"

# --------------------------------------------------------------------------- #
# Pré-processamento
# --------------------------------------------------------------------------- #
MIN_TOKEN_LEN = 2            # descarta tokens muito curtos
REMOVE_STOPWORDS = True

# --------------------------------------------------------------------------- #
# Word2Vec Average
# --------------------------------------------------------------------------- #
W2V_VECTOR_SIZE = 200        # dimensão d dos vetores
W2V_WINDOW = 5
W2V_MIN_COUNT = 3
W2V_EPOCHS = 8
W2V_WORKERS = 4

# --------------------------------------------------------------------------- #
# Sentence Embeddings
# --------------------------------------------------------------------------- #
# Modelo pequeno e rápido (384 dimensões). Roda em CPU.
SENTENCE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --------------------------------------------------------------------------- #
# HNSW (hnswlib)
# --------------------------------------------------------------------------- #
HNSW_SPACE = "cosine"        # "cosine" | "l2" | "ip"
HNSW_M = 16                  # nº de conexões por nó (grau do grafo)
HNSW_EF_CONSTRUCTION = 200   # qualidade da construção (maior = melhor/lento)
HNSW_EF_SEARCH = 64          # qualidade da busca (maior = mais recall/lento)

# --------------------------------------------------------------------------- #
# LLM local (Phi-3 Mini)
# --------------------------------------------------------------------------- #
LLM_BACKEND = "ollama"       # "ollama" | "transformers" | "none"
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "phi3"        # `ollama pull phi3`
HF_MODEL = "microsoft/Phi-3-mini-4k-instruct"
LLM_MAX_TOKENS = 400
LLM_TEMPERATURE = 0.3

# --------------------------------------------------------------------------- #
# Recuperação
# --------------------------------------------------------------------------- #
TOP_K = 5                    # nº de sinopses recuperadas para montar a resposta
