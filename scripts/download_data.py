"""
Baixa e extrai o CMU Movie Summary Corpus.

Uso:
    python scripts/download_data.py

Baixa ``MovieSummaries.tar.gz`` (~46 MB compactado; ~200 MB extraído) de
http://www.cs.cmu.edu/~ark/personas/ e extrai em ``data/MovieSummaries/``.

Licença dos dados: CMU Movie Summary Corpus (Bamman, O'Connor & Smith, 2013),
disponibilizado livremente para pesquisa. Cite o artigo original ao usar.
"""
from __future__ import annotations

import sys
import tarfile
import urllib.request
from pathlib import Path

# Permite rodar como script solto (adiciona a raiz do projeto ao path).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 // total_size)
        mb = downloaded / (1024 * 1024)
        print(f"\r  baixando... {pct:3d}%  ({mb:6.1f} MB)", end="", flush=True)


def main() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = config.DATA_DIR / "MovieSummaries.tar.gz"

    if config.PLOT_SUMMARIES_FILE.exists():
        print(f"Corpus já presente em {config.CORPUS_DIR}. Nada a fazer.")
        return

    if not archive.exists():
        print(f"Baixando de {config.CORPUS_URL}")
        try:
            urllib.request.urlretrieve(config.CORPUS_URL, archive, _progress)
            print()
        except Exception as exc:  # noqa: BLE001
            print(f"\nFalha no download: {exc}")
            print("Baixe manualmente de http://www.cs.cmu.edu/~ark/personas/ "
                  f"e coloque o .tar.gz em {config.DATA_DIR}")
            sys.exit(1)

    print(f"Extraindo em {config.DATA_DIR} ...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(config.DATA_DIR, filter="data")
    print(f"Pronto. Sinopses em {config.PLOT_SUMMARIES_FILE}")


if __name__ == "__main__":
    main()
