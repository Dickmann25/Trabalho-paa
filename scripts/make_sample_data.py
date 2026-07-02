"""
Gera uma amostra pequena e sintética no formato do CMU Movie Summary Corpus.

Serve para testar o pipeline inteiro (pré-processamento, embeddings, índices,
LLM/template) SEM precisar baixar o corpus real de ~200 MB. Cria:

    data/MovieSummaries/plot_summaries.txt
    data/MovieSummaries/movie.metadata.tsv

Uso:
    python scripts/make_sample_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# (título, ano, [gêneros], sinopse) — sinopses curtas mas semanticamente ricas.
SAMPLE = [
    ("The Deep Signal", "1998", ["Science Fiction", "Thriller"],
     "A lonely radio astronomer detects a repeating signal from deep space and "
     "slowly realizes it is a warning about an approaching cosmic catastrophe. "
     "She races against skeptical governments to decode the alien message."),
    ("Iron Harvest", "2005", ["War", "Drama"],
     "During a brutal winter siege, a young soldier questions his orders as his "
     "battalion is slowly destroyed. The film follows his moral struggle between "
     "duty and survival amid the horrors of trench warfare."),
    ("Paper Lanterns", "2011", ["Romance", "Drama"],
     "Two strangers meet at a summer festival in a small coastal town and fall in "
     "love over a single night, exchanging letters that reshape both their lives "
     "across the following decade."),
    ("The Last Algorithm", "2019", ["Science Fiction", "Mystery"],
     "A brilliant but reclusive programmer builds an artificial intelligence that "
     "begins predicting crimes before they happen, forcing her to confront whether "
     "free will can survive perfect prediction."),
    ("Midnight Diner", "2003", ["Comedy", "Drama"],
     "In a tiny diner that only opens after midnight, a gruff cook serves quiet "
     "regulars whose intertwined stories of loss, hope, and second chances unfold "
     "one dish at a time."),
    ("Crimson Peak Heist", "2014", ["Crime", "Action"],
     "A retired thief is pulled back for one last job: robbing an impregnable "
     "mountain vault. Betrayal splinters the crew as they climb toward a fortune "
     "that may not exist."),
    ("Whispering Pines", "1997", ["Horror", "Mystery"],
     "A family moves into an isolated forest cabin and is haunted by the voices of "
     "children who vanished decades earlier, pulling them into the woods' dark "
     "history."),
    ("Orbit of Two", "2022", ["Science Fiction", "Romance"],
     "Two astronauts stranded on a failing space station must repair their craft "
     "while confronting a growing bond that complicates the impossible choice of "
     "who gets the single working escape pod."),
    ("The Painter's Debt", "2008", ["Drama", "History"],
     "A struggling Renaissance painter accepts a commission from a powerful "
     "merchant, only to discover the portrait hides a secret that could topple a "
     "city-state."),
    ("Neon Runners", "2016", ["Action", "Science Fiction"],
     "In a rain-soaked future city, a courier who smuggles data in her own "
     "bloodstream uncovers a conspiracy that turns the entire megacorporation "
     "against her in a neon-lit chase for survival."),
    ("Grandma's War", "2001", ["Comedy", "Family"],
     "When their fierce grandmother moves in, three siblings wage a hilarious "
     "domestic campaign of pranks and truces that slowly heals a fractured "
     "family."),
    ("Silent Orchard", "2013", ["Drama", "Mystery"],
     "A detective returns to her childhood village to investigate a disappearance "
     "and finds the quiet apple orchard where she grew up hiding a decades-old "
     "crime."),
]


def main() -> None:
    config.CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    with config.PLOT_SUMMARIES_FILE.open("w", encoding="utf-8") as fh:
        for i, (_, _, _, summary) in enumerate(SAMPLE, start=1000):
            fh.write(f"{i}\t{summary}\n")

    with config.METADATA_FILE.open("w", encoding="utf-8") as fh:
        for i, (title, year, genres, _) in enumerate(SAMPLE, start=1000):
            genre_dict = {f"/m/g{j}": g for j, g in enumerate(genres)}
            cols = [
                str(i), f"/m/f{i}", title, f"{year}-01-01",
                "", "", "{}", "{}", json.dumps(genre_dict),
            ]
            fh.write("\t".join(cols) + "\n")

    print(f"Amostra criada: {len(SAMPLE)} filmes")
    print(f"  {config.PLOT_SUMMARIES_FILE}")
    print(f"  {config.METADATA_FILE}")


if __name__ == "__main__":
    main()
