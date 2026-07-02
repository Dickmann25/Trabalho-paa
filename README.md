# Busca Semântica de Filmes + Phi-3 Mini

Projeto da disciplina **Projeto e Análise de Algoritmos (117536 — UnB)**, 1/2026.

Sistema de perguntas e respostas sobre filmes: o usuário faz uma pergunta em
linguagem natural, o sistema faz **busca semântica** no *CMU Movie Summary
Corpus* e a LLM local **Phi-3 Mini** redige a resposta a partir das sinopses
recuperadas.

O foco de PAA é **comparar quatro técnicas de busca** — similaridade de cosseno,
Word2Vec Average, Sentence Embeddings e HNSW — em **desempenho e complexidade**.

**Integrantes:** Adriele Evellen Alves de Abreu (202042785), João Vitor Dickmann
(211042757), Luiz Felipe Ducat (231035400), Daniel Monteiro Oliveira (202006608).

**Tecnologias:** Python 3.10+ · Word2Vec (gensim) · Sentence Embeddings
(sentence-transformers) · HNSW (hnswlib) · Phi-3 Mini (Ollama).

---

## 1. Como funciona

```
pergunta em linguagem natural
        │
        ▼
 [1] pré-processamento (tokenização, stopwords)
        │
        ▼
 [2] embedding da query         ┌─────────────────────────────┐
   Word2Vec Avg  OU  Sentence   │  vetores dos documentos já   │
        │                       │  indexados (offline):        │
        ▼                       │   Brute-Force  OU  HNSW      │
 [3] busca por similaridade ────┤                             │
     de cosseno (top-k)         └─────────────────────────────┘
        │
        ▼
 [4] Phi-3 Mini formata a resposta usando só as sinopses recuperadas
        │
        ▼
 resposta em linguagem natural
```

A LLM **não** recupera filmes — ela só apresenta o que a busca encontrou. Isso
evita alucinação de filmes fora da base.

## 2. Instalação

```bash
pip install -r requirements.txt        # ou: make install
```

Para o backend de LLM recomendado (Ollama):

```bash
# instale o Ollama de https://ollama.com , depois:
ollama pull phi3
```

## 3. Dados

**Opção A — amostra sintética (offline, para testar rápido):**

```bash
python scripts/make_sample_data.py     # ou: make sample
```

**Opção B — corpus real da CMU (~46 MB compactado, ~42 mil filmes):**

```bash
python scripts/download_data.py        # ou: make data
```

## 4. Uso

REPL interativo (Word2Vec + HNSW + Phi-3 via Ollama):

```bash
python -m app.cli --embedder word2vec_avg --index hnsw       # make run
```

Pergunta única, sem LLM (resposta por template — 100% offline):

```bash
python -m app.cli --embedder sentence_emb --index brute_force \
    --llm none --show-docs \
    --question "a movie about an alien signal warning of catastrophe"
```

Flags principais: `--embedder {word2vec_avg,sentence_emb}`,
`--index {brute_force,hnsw}`, `--llm {ollama,transformers,none}`,
`--limit N` (limita nº de filmes p/ máquinas fracas), `--show-docs`.

## 5. As quatro técnicas e suas complexidades

Sejam **N** = nº de documentos, **d** = dimensão do vetor, **L** = nº de tokens
de um documento, **M** = grau do grafo HNSW.

| Técnica | Papel | Construção | Consulta | Espaço | Exato? |
|---|---|---|---|---|---|
| **Similaridade de cosseno (força bruta)** | índice | O(N·d) | **O(N·d)** | O(N·d) | Sim (100% recall) |
| **Word2Vec Average** | embedding | treino O(E·T·w·d); codificar doc O(L·d) | — | O(N·d), d≈200 | — |
| **Sentence Embeddings** | embedding | pré-treinado (sem treino nosso); codificar doc O(L²·h) | — | O(N·d), d≈384 | — |
| **HNSW** | índice | O(N·log N·d) | **O(log N·d)** | O(N·d + N·M) | Aproximado |

Observações:
- **Embedding × índice são ortogonais.** Word2Vec e Sentence produzem vetores;
  Brute-Force e HNSW indexam esses vetores. Dá para combinar qualquer par.
- O ganho central do projeto é o índice HNSW derrubar a consulta de **O(N·d)**
  para **O(log N·d)**, ao custo de (i) busca *aproximada* e (ii) construção mais
  cara, paga uma vez.
- Word2Vec Average é barato (d pequeno, ignora ordem das palavras). Sentence
  Embeddings costuma dar melhor qualidade semântica, mas a codificação é
  quadrática no comprimento da frase (self-attention).

## 6. Resultados empíricos (benchmark)

`python scripts/scaling_benchmark.py` — vetores sintéticos, d=200, k=5, 100
consultas. Latência **por consulta**:

| N | Brute-Force query | HNSW query (ef=64) | Speedup | HNSW build |
|---:|---:|---:|---:|---:|
| 1.000   | 0,030 ms | 0,056 ms | 0,5× | 0,08 s |
| 10.000  | 0,452 ms | 0,160 ms | 2,8× | 3,2 s |
| 50.000  | 1,958 ms | 0,217 ms | 9,0× | 26,9 s |
| 100.000 | 3,593 ms | 0,283 ms | **12,7×** | 63,7 s |

A consulta da força bruta cresce **linearmente** com N (0,03 → 3,59 ms, ~120×
de 1k a 100k), enquanto a do HNSW cresce de forma quase **logarítmica** (0,06 →
0,28 ms, só ~5×). Abaixo de ~5 mil documentos a força bruta é competitiva (e é
exata); acima disso o HNSW domina.

**Trade-off recall × latência (N=100k, controlado por `ef`):**

| ef | recall@5 | HNSW query | (brute-force = 4,5 ms, exato) |
|---:|---:|---:|---|
| 64  | 0,62 | 0,30 ms | |
| 128 | 0,65 | 0,49 ms | |
| 256 | 0,71 | 0,78 ms | |
| 512 | 0,80 | 1,53 ms | |

> ⚠️ Estes recalls são **pessimistas de propósito**: vetores gaussianos
> aleatórios em alta dimensão são o pior caso para busca aproximada (maldição da
> dimensionalidade — todos os pontos ficam quase equidistantes). Em embeddings
> **reais** de sinopses, que têm estrutura/clusters, o recall a `ef=64` fica
> tipicamente acima de 0,95. O parâmetro `ef` é o botão que troca recall por
> latência.

## 7. Como isto responde à apresentação (itens 1–13)

1. **Integrantes** → topo deste README.
2. **Linguagens/bibliotecas e licenças** → `requirements.txt` (numpy BSD, gensim
   LGPL-2.1, hnswlib Apache-2.0, sentence-transformers Apache-2.0, requests
   Apache-2.0, pytest MIT). Phi-3 Mini: licença MIT (Microsoft).
3. **Programas** → Python; Ollama como "servidor" local da LLM; os dados/índices
   ficam em arquivos (`data/`), sem SGBD externo.
4. **Como funciona** → seção 1.
5. **Dados de treinamento** → CMU Movie Summary Corpus (`scripts/download_data.py`),
   ~46 MB compactado, ~42 mil sinopses + metadados.
6. **Pré-processamento e complexidade** → `src/preprocessing.py`, O(C) no total de
   caracteres.
7. **Treinamento e complexidade** → Word2Vec O(E·T·w·d); Sentence Embeddings é
   pré-treinado (sem treino nosso). Ver `src/embeddings/`.
8. **Como o servidor forma a resposta e complexidade** → `src/llm/phi3_formatter.py`;
   inferência do Transformer ~O((P+T)·T·h) no tamanho do contexto.
9. **O que é possível com os recursos disponíveis** → em CPU comum, Word2Vec+HNSW
   roda o corpus inteiro; Sentence Embeddings é viável com batching; Phi-3 Mini
   roda em CPU via Ollama (quantizado).
10. **Tempo por fase** → tabelas da seção 6 + os prints de tempo do próprio
    pipeline (`[dados]`, `[embedder]`, `[índice]`).
11. **Tempo de treino × qualidade** → mais épocas/dimensão no Word2Vec melhoram a
    qualidade do embedding até saturar; `ef_construction`/`M` melhoram o grafo HNSW.
12. **Tempo de inferência × qualidade** → `ef` (seção 6) e o tamanho do prompt da
    LLM controlam qualidade vs. latência.
13. **Demais aspectos** → arquitetura desacoplada (embedding/índice/LLM plugáveis),
    cache de embeddings, fallback sem LLM, suíte de testes.

## 8. Estrutura do projeto

```
movie_semantic_search/
├── config.py                  # hiperparâmetros e caminhos
├── requirements.txt           # dependências + licenças
├── Makefile                   # atalhos (install/sample/data/test/bench/run)
├── scripts/
│   ├── download_data.py       # baixa o CMU Movie Summary Corpus
│   ├── make_sample_data.py    # amostra sintética p/ testes offline
│   └── scaling_benchmark.py   # benchmark de escala (O(N) vs O(log N))
├── src/
│   ├── data_loader.py         # parsing do corpus
│   ├── preprocessing.py       # tokenização + stopwords
│   ├── embeddings/            # word2vec_avg.py, sentence_emb.py (+ base)
│   ├── search/                # brute_force.py, hnsw_index.py (+ base)
│   ├── llm/phi3_formatter.py  # Phi-3 (Ollama/Transformers/template)
│   ├── pipeline.py            # orquestra tudo
│   └── benchmark.py           # métricas de desempenho e recall
├── app/cli.py                 # interface de linha de comando + REPL
└── tests/test_pipeline.py     # pytest
```

## 9. Testes

```bash
python scripts/make_sample_data.py && pytest -q      # make sample && make test
```

## 10. Licença dos dados

CMU Movie Summary Corpus (Bamman, O'Connor & Smith, 2013), disponibilizado para
pesquisa. Cite o artigo original ao utilizar os dados.
