"""Stage 2: does a text copy its sources word for word?

    python -m stylo.memorization --lang uk                      # natural overlap between real books
    python -m stylo.memorization --lang uk --text generated.txt --author "Іван Франко"

A generated text is suspicious when its overlap is above what two *different* books by the
same author share anyway, so the first command gives the baseline for the second.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .corpus import ROOT, load_books
from .normalize import normalize, words

N = 6  # shared runs shorter than this are mostly ordinary phrases


@dataclass(frozen=True)
class Overlap:
    copied_share: float  # share of the text's words lying inside shared runs of >= N words
    longest_run: int     # length of the longest shared run, in words
    longest_text: str


class SourceIndex:
    """Index of the training texts for finding verbatim runs."""

    def __init__(self, sources: list[str], n: int = N):
        self.n = n
        self.sources = [words(s) for s in sources]
        self.positions = defaultdict(list)
        for s, tokens in enumerate(self.sources):
            for i in range(len(tokens) - n + 1):
                self.positions[tuple(tokens[i:i + n])].append((s, i))

    def overlap(self, text: str) -> Overlap:
        tokens, n = words(text), self.n
        copied = [False] * len(tokens)
        best_start = best_length = 0
        for i in range(len(tokens) - n + 1):
            for s, j in self.positions.get(tuple(tokens[i:i + n]), ()):
                source, length = self.sources[s], n
                while (i + length < len(tokens) and j + length < len(source)
                       and tokens[i + length] == source[j + length]):
                    length += 1
                copied[i:i + length] = [True] * length
                if length > best_length:
                    best_start, best_length = i, length
        return Overlap(sum(copied) / max(len(tokens), 1), best_length,
                       " ".join(tokens[best_start:best_start + best_length]))


def baseline(lang: str) -> pd.DataFrame:
    """Each real book against the other books of the same author."""
    books = load_books(lang)
    text = {b.book_id: b.clean_path.read_text(encoding="utf-8") for b in books}
    rows = []
    for book in books:
        others = [text[b.book_id] for b in books
                  if b.author == book.author and b.book_id != book.book_id]
        result = SourceIndex(others).overlap(text[book.book_id])
        rows.append({"author": book.author, "title": book.title,
                     "copied_share": round(result.copied_share, 5),
                     "longest_run": result.longest_run, "longest_text": result.longest_text})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["uk", "en"], required=True)
    parser.add_argument("--text", type=Path, help="generated text to check")
    parser.add_argument("--author", help="whose books the generator was trained on")
    args = parser.parse_args()
    if bool(args.text) != bool(args.author):
        parser.error("--text and --author go together")

    if args.text:
        sources = [b.clean_path.read_text(encoding="utf-8")
                   for b in load_books(args.lang) if b.author == args.author]
        if not sources:
            parser.error(f"no books by {args.author!r} in corpus/books.csv")
        result = SourceIndex(sources).overlap(
            normalize(args.text.read_text(encoding="utf-8"), args.lang))
        print(f"copied share: {result.copied_share:.1%}")
        print(f"longest run:  {result.longest_run} words: {result.longest_text}")
    else:
        table = baseline(args.lang)
        table.to_csv(ROOT / "results" / f"{args.lang}-overlap-baseline.csv", index=False)
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
