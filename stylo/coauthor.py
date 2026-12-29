"""Case study: can the chapters written by a co-author be found inside one novel?

    python -m stylo.coauthor

Panas Myrnyi's "Хіба ревуть воли, як ясла повні?" (UKR18801). According to L. Ushkalov (2019),
Ivan Bilyk wrote chapters XXVII and XXVIII. Every chapter is compared with the rest of the
novel by Burrows's Delta: a co-author's chapter should lie further away than the others.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from lxml import etree

from .corpus import RAW, ROOT, _TEI
from .models import BurrowsDelta
from .normalize import normalize, words

BOOK_ID = "UKR18801"
BILYK = (27, 28)
CHUNK = 1000


def load_chapters() -> list[str]:
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    root = etree.parse(RAW / f"{BOOK_ID}.xml", parser).getroot()
    return [
        normalize(" ".join("".join(p.itertext()) for p in chapter.xpath("t:p", namespaces=_TEI)), "uk")
        for chapter in root.xpath("//t:body//t:div[@type='chapter']", namespaces=_TEI)
    ]


def split(text: str) -> list[str]:
    """Equal chunks, so that short chapters do not look odd only because they are short."""
    tokens = words(text)
    count = max(len(tokens) // CHUNK, 1)
    return [" ".join(part) for part in np.array_split(np.array(tokens, dtype=object), count)]


def distances(chapters: list[str], n_words: int) -> np.ndarray:
    """Mean Delta from the chunks of each chapter to the centre of all other chapters."""
    pieces = [(i, piece) for i, chapter in enumerate(chapters) for piece in split(chapter)]
    index = np.array([i for i, _ in pieces])
    model = BurrowsDelta(n_words).fit([p for _, p in pieces], np.zeros(len(pieces)))
    z = (model._frequencies([p for _, p in pieces]) - model.mean_) / model.std_
    return np.array([
        np.abs(z[index == i] - z[index != i].mean(axis=0)).mean() for i in range(len(chapters))
    ])


def pair_p_value(scores: np.ndarray, pair: tuple[int, int]) -> float:
    """Share of all chapter pairs that are at least as far from the rest as `pair`."""
    observed = scores[[i - 1 for i in pair]].mean()
    sums = np.array([scores[list(p)].mean() for p in combinations(range(len(scores)), 2)])
    return float((sums >= observed - 1e-12).mean())


def main() -> None:
    chapters = load_chapters()
    table = pd.DataFrame({"chapter": range(1, len(chapters) + 1)})
    for n_words in (100, 200, 300, 500):
        scores = distances(chapters, n_words)
        table[f"delta_{n_words}"] = scores.round(4)
        ranks = (-scores).argsort().argsort() + 1
        print(f"{n_words} words: rank of XXVII = {ranks[26]}, XXVIII = {ranks[27]} of {len(scores)}"
              f" (1 = most unusual), p = {pair_p_value(scores, BILYK):.3f}")
    table.to_csv(ROOT / "results" / "coauthor-chapters.csv", index=False)
    print(table.sort_values("delta_300", ascending=False).head(8).to_string(index=False))


if __name__ == "__main__":
    main()
