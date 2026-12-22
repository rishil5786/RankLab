"""Tokenisation shared by every retriever, so comparisons are apples-to-apples."""
import re

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    "a an the and or of to in on for with is are was were be been being "
    "it its this that these those i you he she we they my your his her our their "
    "as at by from not no do does did can could should would will shall may might "
    "have has had having if then than so such into over under between about".split()
)


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def ngrams(tokens: list[str], n_min: int = 1, n_max: int = 1) -> list[str]:
    out = []
    for n in range(n_min, n_max + 1):
        if n == 1:
            out.extend(tokens)
        else:
            out.extend(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return out
