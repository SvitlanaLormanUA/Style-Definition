"""Stage 2: the three style models. All follow the scikit-learn fit/predict interface."""

from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .normalize import words


class BurrowsDelta(ClassifierMixin, BaseEstimator):
    """Burrows's Delta (2002).

    1. Take the `n_words` most frequent words of the training texts.
    2. Turn each text into z-scores of their relative frequencies.
    3. Distance to an author = mean |z_text - z_author|. The nearest author wins.
    """

    def __init__(self, n_words: int = 300):
        self.n_words = n_words

    def _frequencies(self, texts) -> np.ndarray:
        rows = np.zeros((len(texts), len(self.vocabulary_)))
        for i, text in enumerate(texts):
            tokens = words(text)
            counts = Counter(tokens)
            rows[i] = [counts[w] / max(len(tokens), 1) for w in self.vocabulary_]
        return rows

    def fit(self, texts, authors):
        authors = np.asarray(authors)
        totals = Counter(w for t in texts for w in words(t))
        self.vocabulary_ = [w for w, _ in totals.most_common(self.n_words)]
        freq = self._frequencies(texts)
        self.mean_, self.std_ = freq.mean(axis=0), freq.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        z = (freq - self.mean_) / self.std_
        self.classes_ = np.unique(authors)
        self.centroids_ = np.stack([z[authors == a].mean(axis=0) for a in self.classes_])
        return self

    def distances(self, texts) -> np.ndarray:
        """Delta from each text to each author, shape (texts, authors). Lower = closer."""
        z = (self._frequencies(texts) - self.mean_) / self.std_
        return np.abs(z[:, None, :] - self.centroids_[None, :, :]).mean(axis=2)

    def predict(self, texts):
        return self.classes_[self.distances(texts).argmin(axis=1)]


def char_ngrams():
    """Character 3-5-grams within word boundaries + linear SVM."""
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                        max_features=50_000, sublinear_tf=True),
        LinearSVC(class_weight="balanced", random_state=0),
    )


def pos_ngrams():
    """POS-tag 1-3-grams + linear SVM. Input: space-separated tags, not raw text."""
    return make_pipeline(
        TfidfVectorizer(analyzer="word", token_pattern=r"\S+", lowercase=False,
                        ngram_range=(1, 3), min_df=3, sublinear_tf=True),
        LinearSVC(class_weight="balanced", random_state=0),
    )
