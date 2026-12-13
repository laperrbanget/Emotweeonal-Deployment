
"""Definisi artefak model Emotweeonal (Fase 1 deployment).

Satu objek Pipeline = preprocessing -> TF-IDF -> LinearSVC, supaya input
mentah (tweet) bisa langsung diprediksi tanpa langkah manual di luar artefak.
"""
from functools import lru_cache

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocess import preprocess_text

LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

LABEL_MAPPING = {
    "anger": "marah",
    "disgust": "jijik",
    "fear": "takut",
    "joy": "senang",
    "sadness": "sedih",
    "surprise": "heran",
}

# M_best hasil S2 (results/best_classical.json)
TFIDF_BEST = dict(ngram_range=(1, 1), min_df=1, sublinear_tf=True)
CLF_BEST = dict(C=0.1, class_weight=None, random_state=42)


@lru_cache(maxsize=20000)
def _prep_cached(text):
    return preprocess_text(text)


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Terapkan src.preprocess.preprocess_text (identik dengan notebook S0-S5)."""

    def __init__(self, remove_stop=True, stem=True, cache=True):
        self.remove_stop = remove_stop
        self.stem = stem
        self.cache = cache

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = []
        for t in X:
            t = "" if t is None else str(t)
            if self.cache and self.remove_stop and self.stem:
                out.append(_prep_cached(t))
            else:
                out.append(preprocess_text(t, remove_stop=self.remove_stop, stem=self.stem))
        return out


def build_pipeline(tfidf_params=None, clf_params=None):
    tf = {**TFIDF_BEST, **(tfidf_params or {})}
    clf = {**CLF_BEST, **(clf_params or {})}
    return Pipeline([
        ("prep", TextPreprocessor()),
        ("tfidf", TfidfVectorizer(**tf)),
        ("clf", LinearSVC(**clf)),
    ])
