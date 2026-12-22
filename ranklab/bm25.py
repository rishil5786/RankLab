"""BM25 over an inverted index, implemented from scratch.

Why from scratch: for an Applied Sciences role the ranking function *is* the
product. Owning the implementation means every parameter (k1, b, IDF variant)
is an explicit experiment knob instead of a library default.
"""
import math
from collections import Counter, defaultdict

from .tokenize import tokenize


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self.doc_len: list[int] = []
        self.avgdl = 0.0
        self.idf: dict[str, float] = {}
        # term -> list of (doc_index, term_frequency)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def fit(self, doc_ids: list[str], texts: list[str]) -> "BM25":
        self.doc_ids = list(doc_ids)
        n = len(texts)
        df: Counter = Counter()
        tokenised = []
        for text in texts:
            toks = tokenize(text)
            tokenised.append(toks)
            df.update(set(toks))
        self.doc_len = [len(t) for t in tokenised]
        self.avgdl = sum(self.doc_len) / max(n, 1)
        # Robertson IDF with +1 smoothing so it never goes negative.
        self.idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        for idx, toks in enumerate(tokenised):
            for term, tf in Counter(toks).items():
                self.postings[term].append((idx, tf))
        return self

    def search(self, query: str, top_k: int = 100) -> list[tuple[str, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in tokenize(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf in self.postings[term]:
                dl = self.doc_len[idx]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[idx] += idf * tf * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(self.doc_ids[i], s) for i, s in ranked]
