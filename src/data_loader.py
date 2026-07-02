"""
Carregamento e parsing do CMU Movie Summary Corpus.

O corpus é composto por dois arquivos que nos interessam:

* ``plot_summaries.txt`` — TSV com ``<wikipedia_id>\\t<sinopse>``.
* ``movie.metadata.tsv`` — metadados; usamos ID, título, ano e gêneros.

A classe :class:`Movie` junta as duas fontes pelo ``wikipedia_id``.

Complexidade do carregamento: O(N) no número de filmes (uma passada por cada
arquivo), com N ≈ 42.000 sinopses no corpus completo.
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import config


@dataclass
class Movie:
    """Um filme com a sinopse e os metadados relevantes."""
    wiki_id: str
    title: str
    year: str
    genres: list[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "wiki_id": self.wiki_id,
            "title": self.title,
            "year": self.year,
            "genres": self.genres,
            "summary": self.summary,
        }


def _parse_metadata(metadata_file: Path) -> dict[str, dict]:
    """
    Lê ``movie.metadata.tsv`` e devolve ``{wiki_id: {title, year, genres}}``.

    Formato das colunas (tab-separated):
    0: Wikipedia movie ID
    1: Freebase movie ID
    2: Nome do filme
    3: Data de lançamento
    4: Bilheteria
    5: Duração
    6: Idiomas   (dict Freebase serializado)
    7: Países    (dict Freebase serializado)
    8: Gêneros   (dict Freebase serializado, ex: {"/m/...": "Drama"})
    """
    meta: dict[str, dict] = {}
    if not metadata_file.exists():
        return meta

    with metadata_file.open(encoding="utf-8") as fh:
        for line in fh:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            wiki_id = cols[0]
            title = cols[2]
            release = cols[3]
            year = release[:4] if release else ""
            # Os gêneros vêm como dict JSON {freebase_id: nome}
            try:
                genres = list(json.loads(cols[8]).values())
            except (json.JSONDecodeError, ValueError):
                genres = []
            meta[wiki_id] = {"title": title, "year": year, "genres": genres}
    return meta


def load_movies(
    plot_file: Path | None = None,
    metadata_file: Path | None = None,
    limit: int | None = None,
) -> list[Movie]:
    """
    Carrega os filmes com sinopse + metadados.

    Args:
        plot_file: caminho do ``plot_summaries.txt``.
        metadata_file: caminho do ``movie.metadata.tsv``.
        limit: se definido, carrega no máximo ``limit`` filmes (útil para testes
            e para máquinas com pouca memória).

    Returns:
        Lista de :class:`Movie` (apenas os que possuem sinopse).
    """
    plot_file = plot_file or config.PLOT_SUMMARIES_FILE
    metadata_file = metadata_file or config.METADATA_FILE

    if not plot_file.exists():
        raise FileNotFoundError(
            f"Sinopses não encontradas em {plot_file}. "
            "Rode `python scripts/download_data.py` primeiro."
        )

    meta = _parse_metadata(metadata_file)

    movies: list[Movie] = []
    with plot_file.open(encoding="utf-8") as fh:
        for line in fh:
            wiki_id, _, summary = line.partition("\t")
            summary = summary.strip()
            if not summary:
                continue
            m = meta.get(wiki_id, {})
            movies.append(
                Movie(
                    wiki_id=wiki_id,
                    title=m.get("title", f"(desconhecido {wiki_id})"),
                    year=m.get("year", ""),
                    genres=m.get("genres", []),
                    summary=summary,
                )
            )
            if limit is not None and len(movies) >= limit:
                break
    return movies


def iter_summaries(movies: list[Movie]) -> Iterator[str]:
    """Itera apenas sobre os textos das sinopses (para treinar embeddings)."""
    for m in movies:
        yield m.summary
