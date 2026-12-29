# Authorial Style Evaluation: Corpus and Baseline Models

Stages 1–2 of the thesis: a bilingual prose corpus and three style models evaluated on books unseen by the model.

## Setup & Usage

Requires Python 3.13 (tested on this version).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m stylo.corpus                              # download and clean 55 books
python -m stylo.evaluate --lang uk --size 1000      # or --lang en, --size 500
python -m stylo.memorization --lang uk              # natural overlap between an author's books
python -m stylo.coauthor                            # Bilyk's chapters in "Khiba revut voly…"
python -m pytest

```

The first evaluation run is slow due to part-of-speech tagging; subsequent runs load cached tags from `data/pos`.

## Repository Structure

| File | Description |
| --- | --- |
| `corpus/books.csv` | List of books with links to pinned versions. Edit a row here to add or remove a book |
| `stylo/normalize.py` | Removes edition artifacts: quotation marks, apostrophes, dashes, stress marks, Latin letters inside Cyrillic words |
| `stylo/corpus.py` | Downloading, text extraction from TEI-XML, and chunking |
| `stylo/models.py` | Burrows' Delta, character n-grams + SVM, POS n-grams + SVM |
| `stylo/memorization.py` | Searches for verbatim text overlaps with the author's books |
| `stylo/coauthor.py` | Separate test: whether a co-author's chapters are detectable inside a novel |
| `stylo/pos.py` | Part-of-speech tagging via spaCy |
| `stylo/evaluate.py` | Validation; writes results to `results/` |

## Corpus

Source: [ELTeC](https://github.com/COST-ELTeC), public domain texts, CC BY 4.0 annotations.
Ukrainian subset: 8 authors, 25 books. English subset: 10 authors, 30 books.
An author is included if they have at least 3 books. Up to 15,000 words are sampled evenly across each book.

Citation for the Ukrainian subset:

> Ukrainian Novel Corpus (ELTeC-ukr), edited by Dmytro Yesypenko and Mykhailo Nazarenko, Version 0.5.0, April 2021. DOI: 10.5281/zenodo.4662731

## Results

Share of correctly attributed chunks. "Unseen Book": the test book was not in the training set. "Random": chunks from the same book appear in both training and test sets.

| Language | Words per chunk | Model | Unseen Book | Random | Books correct |
| --- | --- | --- | --- | --- | --- |
| Ukrainian | 1000 | character n-grams | 0.856 | 1.000 | 23/25 |
| Ukrainian | 1000 | Burrows' Delta | 0.784 | 0.946 | 23/25 |
| Ukrainian | 1000 | POS n-grams | 0.635 | 0.904 | 22/25 |
| Ukrainian | 500 | character n-grams | 0.830 | 1.000 | 22/25 |
| Ukrainian | 500 | Burrows' Delta | 0.710 | 0.867 | 19/25 |
| Ukrainian | 500 | POS n-grams | 0.593 | 0.870 | 21/25 |
| Ukrainian | 250 | character n-grams | 0.817 | 0.998 | 25/25 |
| Ukrainian | 250 | Burrows' Delta | 0.621 | 0.770 | 17/25 |
| Ukrainian | 250 | POS n-grams | 0.532 | 0.795 | 20/25 |
| English | 1000 | character n-grams | 0.660 | 0.998 | 24/30 |
| English | 1000 | Burrows' Delta | 0.591 | 0.720 | 24/30 |
| English | 1000 | POS n-grams | 0.602 | 0.807 | 27/30 |
| English | 500 | character n-grams | 0.607 | 0.988 | 27/30 |
| English | 500 | Burrows' Delta | 0.426 | 0.538 | 15/30 |
| English | 500 | POS n-grams | 0.527 | 0.731 | 27/30 |
| English | 250 | character n-grams | 0.559 | 0.979 | 26/30 |
| English | 250 | Burrows' Delta | 0.334 | 0.398 | 10/30 |
| English | 250 | POS n-grams | 0.420 | 0.641 | 27/30 |

The thesis should report the "Unseen Book" scores. "Random" illustrates how much plot and character names inflate the accuracy.

## Memorization Check

Metrics: share of words in verbatim overlaps of 6 or more words, and length of the longest overlap.
Baseline (natural overlap between different authentic books by the same author, maximum across the corpus):

| Language | Share of words in overlaps | Longest overlap |
| --- | --- | --- |
| Ukrainian | 0.14% | 8 words |
| English | 1.3% | 12 words |

Generated text with noticeably higher values is likely copying the original. To check it:

```bash
python -m stylo.memorization --lang uk --text generated.txt --author "Іван Франко"

```

## Co-author in *Khiba revut voly, yak yasla povni?* (*Do Oxen Low When Mangers Are Full?*)

According to L. Ushkalov (2019, DOI 10.33608/0236-1477.2019.05.3-14), Ivan Bilyk wrote chapters XXVII and XXVIII along with several passages in other chapters.
Each of the 30 chapters was compared against the rest of the novel using Burrows' Delta. Across different numbers of most frequent words (100, 200, 300, 500), chapter XXVII ranks 4th–8th in distinctiveness and XXVIII ranks 11th–13th, with p = 0.10–0.21.
Conclusion: Delta does not distinguish Bilyk's chapters from the rest of the novel. Possible reasons: Bilyk edited the entire text, and the chapters themselves contain only about 9,000 words.

## Limitations / Edge Cases

* *Khiba revut voly, yak yasla povni?* has two authors, yet is labeled in the corpus solely under Panas Myrnyi. Used as an edge case.
* All three books by Kashchenko are Cossack historical fiction from a 1919 edition. His 100% score may reflect genre and edition rather than style alone.
* The Ukrainian texts come from various modern online editions, whose orthography may have been modernized inconsistently.
* spaCy is trained on modern language, so POS tagging on 19th-century prose produces more errors. Tagging accuracy has not been manually verified.
* Model hyperparameters (300 words for Delta, 3–5-grams) use typical defaults without tuning.
