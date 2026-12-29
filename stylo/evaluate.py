"""Stage 2: validation of the style models.

    python -m stylo.evaluate --lang uk --size 1000

Every model is scored under two protocols:
  book    leave-one-book-out: the test book is never seen in training. Report this one.
  random  chunks of one book land in both train and test. Kept only to show how much
          plot and character names inflate the score.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict

from .corpus import ROOT, load_chunks
from .models import BurrowsDelta, char_ngrams, pos_ngrams
from .pos import tag


def majority(labels) -> str:
    names, counts = np.unique(labels, return_counts=True)
    return names[counts.argmax()]


def evaluate(lang: str, size: int, max_words: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    chunks = load_chunks(lang, size, max_words)
    texts = np.array([c.text for c in chunks], dtype=object)
    authors = np.array([c.author for c in chunks])
    books = np.array([c.book_id for c in chunks])
    tags = np.array(tag(list(texts), lang), dtype=object)

    models = {
        "delta": (BurrowsDelta(), texts),
        "char": (char_ngrams(), texts),
        "pos": (pos_ngrams(), tags),
    }
    protocols = {
        "book": LeaveOneGroupOut(),
        "random": StratifiedKFold(n_splits=5, shuffle=True, random_state=0),
    }
    scores = []
    predictions = pd.DataFrame({"author": authors, "book_id": books})
    for name, (model, inputs) in models.items():
        for protocol, cv in protocols.items():
            predicted = cross_val_predict(
                model, inputs, authors, cv=cv, n_jobs=-1,
                groups=books if protocol == "book" else None,
            )
            row = {
                "lang": lang, "size": size, "model": name, "protocol": protocol,
                "chunks": len(chunks), "authors": len(set(authors)),
                "accuracy": accuracy_score(authors, predicted),
                "macro_f1": f1_score(authors, predicted, average="macro"),
            }
            if protocol == "book":
                predictions[name] = predicted
                ids = np.unique(books)
                hits = [majority(predicted[books == b]) == authors[books == b][0] for b in ids]
                row["books_correct"] = f"{sum(hits)}/{len(ids)}"
            scores.append(row)
    return pd.DataFrame(scores), predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["uk", "en"], required=True)
    parser.add_argument("--size", type=int, default=1000, help="words per chunk")
    parser.add_argument("--max-words", type=int, default=15_000, help="per book")
    args = parser.parse_args()

    scores, predictions = evaluate(args.lang, args.size, args.max_words)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stem = f"{args.lang}-{args.size}"
    scores.round(3).to_csv(out / f"{stem}-scores.csv", index=False)
    predictions.to_csv(out / f"{stem}-predictions.csv", index=False)
    print(scores.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
