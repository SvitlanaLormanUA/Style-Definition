"""Stage 1: download the books listed in corpus/books.csv, clean them, cut into chunks.

    python -m stylo.corpus
"""

import csv
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from lxml import etree

from .normalize import normalize, words

ROOT = Path(__file__).resolve().parent.parent
BOOKS_CSV = ROOT / "corpus" / "books.csv"
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"

_TEI = {"t": "http://www.tei-c.org/ns/1.0"}
# Prose paragraphs only: no headings, no editors' notes, no paragraphs nested in others.
_PARAGRAPHS = "//t:text/t:body//t:p[not(ancestor::t:note) and not(ancestor::t:p)]"


@dataclass(frozen=True)
class Book:
    lang: str
    author: str
    book_id: str
    title: str
    url: str

    @property
    def clean_path(self) -> Path:
        return CLEAN / f"{self.book_id}.txt"


@dataclass(frozen=True)
class Chunk:
    author: str
    book_id: str
    text: str


def load_books(lang: str | None = None) -> list[Book]:
    with open(BOOKS_CSV, encoding="utf-8", newline="") as f:
        books = [Book(**row) for row in csv.DictReader(f)]
    return [b for b in books if lang in (None, b.lang)]


def extract_text(tei: bytes, lang: str) -> str:
    """TEI-XML -> normalised text, one paragraph per line."""
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True)
    root = etree.fromstring(tei, parser)
    paragraphs = []
    for p in root.xpath(_PARAGRAPHS, namespaces=_TEI):
        raw = "".join(p.xpath(".//text()[not(ancestor::t:note or ancestor::t:ref)]", namespaces=_TEI))
        if text := normalize(raw, lang):
            paragraphs.append(text)
    return "\n".join(paragraphs)


def build() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    CLEAN.mkdir(parents=True, exist_ok=True)
    totals: dict[tuple[str, str], list[int]] = defaultdict(list)
    for book in load_books():
        raw_path = RAW / f"{book.book_id}.xml"
        if not raw_path.exists():
            with urllib.request.urlopen(book.url, timeout=60) as response:
                raw_path.write_bytes(response.read())
        text = extract_text(raw_path.read_bytes(), book.lang)
        book.clean_path.write_text(text, encoding="utf-8")
        totals[book.lang, book.author].append(len(words(text)))
    for (lang, author), counts in totals.items():
        print(f"{lang}  {author:<30} {len(counts)} books  {sum(counts):>9,} words")


def chunk_book(book: Book, size: int, max_words: int) -> list[Chunk]:
    """Cut a book into `size`-word chunks and keep about `max_words`, evenly spread.

    The cap stops one long novel from dominating its author's profile. It is set in words,
    not chunks, so different chunk sizes are compared on the same amount of text.
    Chunks end on paragraph boundaries, so real length is `size` words or slightly more.
    """
    texts, current, count = [], [], 0
    for paragraph in book.clean_path.read_text(encoding="utf-8").splitlines():
        current.append(paragraph)
        count += len(words(paragraph))
        if count >= size:
            texts.append("\n".join(current))
            current, count = [], 0
    max_chunks = max_words // size
    if len(texts) > max_chunks:
        step = len(texts) / max_chunks
        texts = [texts[int(i * step)] for i in range(max_chunks)]
    return [Chunk(book.author, book.book_id, t) for t in texts]


def load_chunks(lang: str, size: int, max_words: int) -> list[Chunk]:
    return [c for b in load_books(lang) for c in chunk_book(b, size, max_words)]


if __name__ == "__main__":
    build()
