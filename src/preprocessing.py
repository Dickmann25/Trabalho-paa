"""
Pré-processamento de texto.

Fluxo: lowercase -> remoção de pontuação/dígitos -> tokenização por espaço ->
remoção de stopwords e tokens curtos.

Complexidade: O(C) no número total de caracteres do corpus (uma passada linear
por sinopse). Cada sinopse de tamanho L custa O(L).

A lista de stopwords é embutida (inglês, pois o corpus é em inglês) para não
depender de download do NLTK. Assim o pré-processamento é 100% reprodutível e
offline.
"""
from __future__ import annotations

import re

import config

# Conjunto compacto de stopwords do inglês (evita dependência do NLTK).
STOPWORDS: frozenset[str] = frozenset(
    """
    a an and are as at be but by for if in into is it no not of on or such that
    the their then there these they this to was will with i you he she we they
    them his her its our your my me him us who whom which what when where why how
    all any both each few more most other some no nor only own same so than too
    very can just don should now about above after again against below between
    down during before further here once out over under up off from has have had
    do does did doing would could may might must shall being been were am
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    """
    Transforma um texto em uma lista de tokens limpos.

    Passos: lowercase, extração de sequências alfabéticas, filtragem de
    stopwords e de tokens com menos de ``MIN_TOKEN_LEN`` caracteres.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    result = []
    for tok in tokens:
        if len(tok) < config.MIN_TOKEN_LEN:
            continue
        if config.REMOVE_STOPWORDS and tok in STOPWORDS:
            continue
        result.append(tok)
    return result


def tokenize_corpus(texts: list[str]) -> list[list[str]]:
    """Tokeniza uma lista de documentos. Retorna lista de listas de tokens."""
    return [tokenize(t) for t in texts]
