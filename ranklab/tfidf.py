"""TF-IDF cosine retrieval with sparse dict vectors (no sklearn needed)."""
import math
from collections import Counter, defaultdict

from .tokenize import ngrams, tokenize


class TfidfRetriever:
    def __init__(self, ngram_max: int = 1, sublinear_tf: bool = True):
        self.ngram_max = ngram_max
        self.sublinear_tf = sublinear_tf
        self.doc_ids: list[str] = []
        self.idf: dict[str, float] = {}
        # term -> list of (doc_index, normalised tf-idf weight)
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)

    def _terms(self, text: str) -> list[str]:
        return ngrams(tokenize(text), 1, self.ngram_max)

    def _vector(self, text: str) -> dict[str, float]:
        counts = Counter(t for t in self._terms(text) if t in self.idf)
        vec = {}
        for term, c in counts.items():
            tf = 1 + math.log(c) if self.sublinear_tf else c
            vec[term] = tf * self.idf[term]
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        return {t: w / norm for t, w in vec.items()}

    def fit(self, doc_ids: list[str], texts: list[str]) -> "TfidfRetriever":
        self.doc_ids = list(doc_ids)
        n = len(texts)
        df: Counter = Counter()
        for text in texts:
            df.update(set(self._terms(text)))
        self.idf = {t: math.log((n + 1) / (f + 1)) + 1 for t, f in df.items()}
        for idx, text in enumerate(texts):
            for term, weight in self._vector(text).items():
                self.postings[term].append((idx, weight))
        return self

    def search(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        qvec = self._vector(query)
        scores: dict[int, float] = defaultdict(float)
        for term, qw in qvec.items():
            for idx, dw in self.postings.get(term, []):
                scores[idx] += qw * dw
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(self.doc_ids[i], s) for i, s in ranked]
